// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `astral-api`: OpenAI-compatible HTTP server for Inkling 2 Mini.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/completions`,
//! `POST /v1/chat/completions` (streaming with `"stream": true`, as Server-Sent Events) and
//! `POST /tokenize`. One engine thread owns the GPU and runs requests one at a time from a
//! bounded queue; with a draft (`--draft`), every request uses DSpark speculative decoding.
//!
//! Decoding is greedy unless the request sets `temperature` above 0; then `top_p` (default 1) and
//! `seed` (default: one per request) apply. A fixed seed gives the same tokens with and without a
//! draft.

#![forbid(unsafe_code)]

pub mod chat;
pub mod engine;
pub mod http;

use astral_core::{AstralError, Result};
use chat::{OutputParser, Part, Specials};
use engine::{Engine, EngineConfig, Event, Job};
use serde_json::{json, Value};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub engine: EngineConfig,
    /// Directory with `tokenizer.json` (the native checkpoint).
    pub tokenizer_dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub model_name: String,
}

struct App {
    engine: Arc<Engine>,
    tok: tokenizers::Tokenizer,
    sp: Specials,
    model: String,
    next_id: AtomicU64,
    /// Start time of the server: part of the tool-call ids, so histories that cross a restart do not collide.
    boot: u64,
}

/// Wall-clock nanoseconds at start (truncated to 64 bits).
fn boot_id() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

/// Loads the model and serves until the process is stopped.
pub fn serve(cfg: ServerConfig) -> Result<()> {
    let tok = tokenizers::Tokenizer::from_file(cfg.tokenizer_dir.join("tokenizer.json")).map_err(|e| AstralError::Invalid(format!("tokenizer: {e}")))?;
    let sp = Specials::from_tokenizer(&tok).map_err(AstralError::Invalid)?;
    let engine = Engine::start(cfg.engine.clone())?;
    let app = Arc::new(App { engine, tok, sp, model: cfg.model_name.clone(), next_id: AtomicU64::new(1), boot: boot_id() });
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| AstralError::Invalid(format!("bind {addr}: {e}")))?;
    eprintln!(
        "astral: serving {} on http://{addr} (context {}, {})",
        cfg.model_name,
        app.engine.capacity,
        if app.engine.draft { format!("DSpark draft, k = {}", app.engine.k) } else { "no draft".into() }
    );
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let app = app.clone();
        let _ = std::thread::Builder::new().name("astral-http".into()).spawn(move || {
            let _ = handle(&app, stream);
        });
    }
    Ok(())
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn handle(app: &App, mut stream: TcpStream) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let Some(req) = http::read_request(&stream)? else { return Ok(()) };
    if req.method == "OPTIONS" {
        return http::respond(&mut stream, 200, "text/plain", b"");
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => http::respond(&mut stream, 200, "text/plain", b"ok"),
        ("GET", "/v1/models") => http::respond_json(
            &mut stream,
            200,
            &json!({ "object": "list", "data": [{ "id": app.model, "object": "model", "created": now(), "owned_by": "astral", "max_model_len": app.engine.capacity }] }),
        ),
        ("POST", p @ ("/v1/completions" | "/v1/chat/completions" | "/tokenize")) => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return http::respond_error(&mut stream, 400, &format!("invalid JSON: {e}")),
            };
            match p {
                "/tokenize" => tokenize(app, &mut stream, &body),
                "/v1/completions" => generate(app, &mut stream, &body, false),
                _ => generate(app, &mut stream, &body, true),
            }
        }
        (_, "/health" | "/v1/models" | "/v1/completions" | "/v1/chat/completions" | "/tokenize") => http::respond_error(&mut stream, 405, "method not allowed"),
        _ => http::respond_error(&mut stream, 404, "not found"),
    }
}

/// `enable_thinking` (top level, else `chat_template_kwargs`), the boolean switch other servers
/// accept: `false` means reasoning effort "none" when the request gives no effort (absent or null);
/// an explicit effort always wins, `true` keeps the default. It must be a boolean or null.
fn thinking_alias(body: &Value, effort: Option<&Value>) -> std::result::Result<Option<Value>, String> {
    if !matches!(effort, None | Some(Value::Null)) {
        return Ok(effort.cloned());
    }
    let flag = body.get("enable_thinking").or_else(|| body.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")));
    match flag {
        None | Some(Value::Null) | Some(Value::Bool(true)) => Ok(effort.cloned()),
        Some(Value::Bool(false)) => Ok(Some(Value::String("none".into()))),
        Some(v) => Err(format!("enable_thinking must be a boolean, got {v}")),
    }
}

/// `(temperature, top_p, seed)` of a request, None for greedy decoding (no temperature, or 0).
fn sampling(body: &Value, default_seed: impl Fn() -> u64) -> std::result::Result<Option<(f32, f32, u64)>, String> {
    let num = |k: &str| match body.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or(format!("{k} must be a number")),
    };
    let (t, top_p) = (num("temperature")?.unwrap_or(0.0), num("top_p")?.unwrap_or(1.0));
    let seed = match body.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().or_else(|| v.as_i64().map(|s| s as u64)).ok_or("seed must be an integer")?),
    };
    if !(0.0..=2.0).contains(&t) {
        return Err(format!("temperature must be between 0 and 2, got {t}"));
    }
    if !(0.0..=1.0).contains(&top_p) {
        return Err(format!("top_p must be between 0 and 1, got {top_p}"));
    }
    // Too small to sample from in f32: greedy, the limit of both.
    if t < 1e-3 || top_p < 1e-6 {
        return Ok(None);
    }
    Ok(Some((t as f32, (top_p as f32).min(1.0), seed.unwrap_or_else(default_seed))))
}

/// The prompt token ids of a request.
fn prompt_ids(app: &App, body: &Value, chat_req: bool) -> std::result::Result<Vec<u32>, String> {
    let text = if chat_req || body.get("messages").is_some() {
        let msgs = body.get("messages").ok_or("missing messages")?;
        let effort = body.get("reasoning_effort").or_else(|| body.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")));
        let effort = thinking_alias(body, effort)?;
        chat::render(msgs, body.get("tools"), effort.as_ref())?
    } else {
        match body.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(a)) if a.iter().all(|x| x.is_u64()) => return Ok(a.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect()),
            Some(Value::Array(a)) if a.len() == 1 => match &a[0] {
                Value::String(s) => s.clone(),
                Value::Array(ids) if ids.iter().all(|x| x.is_u64()) => return Ok(ids.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect()),
                _ => return Err("prompt must be a string or a list of token ids".into()),
            },
            Some(Value::Array(_)) => return Err("batched prompts are not supported; send one prompt per request".into()),
            _ => return Err("missing prompt".into()),
        }
    };
    let enc = app.tok.encode(text.as_str(), false).map_err(|e| format!("tokenize: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn tokenize(app: &App, stream: &mut TcpStream, body: &Value) -> std::io::Result<()> {
    match prompt_ids(app, body, body.get("messages").is_some()) {
        Ok(ids) => http::respond_json(stream, 200, &json!({ "tokens": ids, "count": ids.len(), "max_model_len": app.engine.capacity })),
        Err(e) => http::respond_error(stream, 400, &e),
    }
}

fn stop_strings(body: &Value) -> std::result::Result<Vec<String>, String> {
    let one = |v: &Value| v.as_str().map(str::to_string).ok_or(format!("stop must be a string or a list of strings, got {v}"));
    let all = match body.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.iter().map(one).collect::<std::result::Result<_, _>>()?,
        Some(v) => vec![one(v)?],
    };
    Ok(all.into_iter().filter(|s| !s.is_empty()).collect())
}

/// Bytes at the end of `text` that may be the start of a stop string (the longest suffix that is a
/// proper prefix of one): not sent until the next text decides.
fn held(text: &str, stops: &[String]) -> usize {
    stops.iter().flat_map(|s| s.char_indices().map(move |(i, _)| &s[..i])).filter(|p| text.ends_with(p)).map(str::len).max().unwrap_or(0)
}

/// How far `text` may be shown: up to the first stop string (true: found), else up to what is held back.
fn shown(text: &str, stops: &[String]) -> (usize, bool) {
    match stops.iter().filter_map(|s| text.find(s.as_str())).min() {
        Some(cut) => (cut, true),
        None => (text.len() - held(text, stops), false),
    }
}

/// The output budget asked for: `max_completion_tokens`, else `max_tokens`; null means absent.
fn budget(body: &Value) -> std::result::Result<Option<usize>, String> {
    for k in ["max_completion_tokens", "max_tokens"] {
        match body.get(k) {
            None | Some(Value::Null) => {}
            Some(v) => return v.as_u64().filter(|&m| m >= 1).map(|m| Some(m as usize)).ok_or(format!("{k} must be a positive integer, got {v}")),
        }
    }
    Ok(None)
}

/// How often a running request checks that its client is still connected.
const CLIENT_CHECK: Duration = Duration::from_millis(250);

/// Cancels the job when the request ends for any reason, so a queued job does not start a prefill for nobody.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// `/v1/completions` (`chat_req = false`) and `/v1/chat/completions`.
fn generate(app: &App, stream: &mut TcpStream, body: &Value, chat_req: bool) -> std::io::Result<()> {
    let prompt = match prompt_ids(app, body, chat_req) {
        Ok(p) => p,
        Err(e) => return http::respond_error(stream, 400, &e),
    };
    let cap = app.engine.capacity as usize;
    let room = cap.saturating_sub(prompt.len() + app.engine.margin());
    if room == 0 {
        return http::respond_error(stream, 400, &format!("prompt of {} tokens does not fit the context of {cap}", prompt.len()));
    }
    let asked = match budget(body) {
        Ok(m) => m,
        Err(e) => return http::respond_error(stream, 400, &e),
    };
    if asked.is_some_and(|m| m > room) {
        return http::respond_error(stream, 400, &format!("max_tokens {} exceeds the room left in the context ({room} after a {}-token prompt)", asked.unwrap_or(0), prompt.len()));
    }
    let max_tokens = asked.unwrap_or(if chat_req { room } else { 16.min(room) });
    let ignore_eos = body.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
    let use_draft = body.get("speculative").and_then(|v| v.as_bool()).unwrap_or(true);
    let streaming = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|v| v.as_bool()).unwrap_or(false);
    let sampling = match sampling(body, || now() ^ (app.next_id.load(Ordering::Relaxed) << 40)) {
        Ok(s) => s,
        Err(e) => return http::respond_error(stream, 400, &e),
    };
    let stops = match stop_strings(body) {
        Ok(s) => s,
        Err(e) => return http::respond_error(stream, 400, &e),
    };
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(cancel.clone());
    let job = Job { prompt: prompt.clone(), max_tokens, stop_ids: if ignore_eos { Vec::new() } else { app.sp.stop_ids() }, use_draft, sampling, cancel, tx };
    if let Err(e) = app.engine.submit(job) {
        return http::respond_error(stream, 503, &e);
    }
    let n = app.next_id.fetch_add(1, Ordering::Relaxed);
    let id = format!("{}-{n}", if chat_req { "chatcmpl" } else { "cmpl" });
    let created = now();
    let object = if chat_req { "chat.completion" } else { "text_completion" };
    let chunk_object = if chat_req { "chat.completion.chunk" } else { "text_completion" };
    if streaming {
        http::sse_start(stream)?;
        if chat_req {
            let first = json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "" }, "finish_reason": Value::Null }] });
            http::sse_send(stream, &first.to_string())?;
        }
    }
    let mut parser = OutputParser::new(app.sp.clone());
    let mut ids: Vec<u32> = Vec::new();
    let mut text_emitted = 0usize; // completions: bytes of decoded text already sent
    let mut finish = "length";
    let mut stopped_by_string = false;
    let mut sent = 0usize; // bytes of the answer text released (only tracked with stop strings)
    let mut checked = Instant::now();
    let mut error: Option<String> = None;
    loop {
        let ev = rx.recv_timeout(CLIENT_CHECK);
        if checked.elapsed() >= CLIENT_CHECK {
            if http::client_gone(stream) {
                return Ok(());
            }
            checked = Instant::now();
        }
        let ev = match ev {
            Ok(e) => e,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        match ev {
            Event::Token(t) => {
                ids.push(t);
                // The new text of this token (reasoning or content for chat; all text otherwise).
                let delta: Option<(Part, String)> = if chat_req {
                    parser.push(t, &app.tok)
                } else {
                    let text = app.tok.decode(&ids, true).unwrap_or_default();
                    if text.len() > text_emitted && !text.ends_with('\u{FFFD}') && text.is_char_boundary(text_emitted) {
                        let d = text[text_emitted..].to_string();
                        text_emitted = text.len();
                        Some((Part::Content, d))
                    } else {
                        None
                    }
                };
                let Some((part, mut d)) = delta else { continue };
                // Stop strings apply to the answer text.
                if part == Part::Content && !stops.is_empty() {
                    let full = if chat_req { parser.content.clone() } else { app.tok.decode(&ids, true).unwrap_or_default() };
                    let (end, found) = shown(&full, &stops);
                    d = full.get(sent..end).unwrap_or_default().to_string();
                    sent = sent.max(end);
                    if found && chat_req {
                        parser.content.truncate(end);
                    }
                    stopped_by_string = found;
                }
                if streaming && !d.is_empty() {
                    let delta = if chat_req {
                        if part == Part::Reasoning {
                            json!({ "reasoning_content": d })
                        } else {
                            json!({ "content": d })
                        }
                    } else {
                        Value::Null
                    };
                    let chunk = if chat_req {
                        json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "delta": delta, "finish_reason": Value::Null }] })
                    } else {
                        json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "text": d, "logprobs": Value::Null, "finish_reason": Value::Null }] })
                    };
                    if http::sse_send(stream, &chunk.to_string()).is_err() {
                        return Ok(()); // client gone: dropping rx cancels the request
                    }
                }
                if stopped_by_string {
                    finish = "stop";
                    break; // dropping rx cancels the rest of the generation
                }
            }
            Event::Done { finish: f } => {
                finish = f;
                break;
            }
            Event::Error(e) => {
                error = Some(e);
                break;
            }
        }
    }
    if let Some(e) = error {
        if streaming {
            let _ = http::sse_send(stream, &json!({ "error": { "message": e, "type": "server_error" } }).to_string());
            return http::sse_send(stream, "[DONE]");
        }
        return http::respond_error(stream, 500, &e);
    }
    let tool_calls = if chat_req && finish == "stop" {
        match parser.tool_calls(&format!("{:x}_{n}", app.boot)) {
            Ok(calls) => calls,
            Err(message) => {
                let error = json!({ "error": { "message": message, "type": "server_error", "code": "invalid_tool_call" } });
                if streaming {
                    http::sse_send(stream, &error.to_string())?;
                    return http::sse_send(stream, "[DONE]");
                }
                return http::respond_json(stream, 500, &error);
            }
        }
    } else {
        // A length-limited answer may end before the model finishes the batch.
        Vec::new()
    };
    if !tool_calls.is_empty() {
        finish = "tool_calls";
    }
    // Text still to be streamed: held-back text that did not become a stop string.
    let tail = if streaming && !stops.is_empty() && !stopped_by_string {
        let full = if chat_req { parser.content.clone() } else { app.tok.decode(&ids, true).unwrap_or_default() };
        full.get(sent..).unwrap_or_default().to_string()
    } else {
        String::new()
    };
    let usage = json!({ "prompt_tokens": prompt.len(), "completion_tokens": ids.len(), "total_tokens": prompt.len() + ids.len() });
    if streaming {
        if !tail.is_empty() {
            let choice = if chat_req {
                json!({ "index": 0, "delta": { "content": tail }, "finish_reason": Value::Null })
            } else {
                json!({ "index": 0, "text": tail, "logprobs": Value::Null, "finish_reason": Value::Null })
            };
            http::sse_send(stream, &json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [choice] }).to_string())?;
        }
        let mut fin_delta = json!({});
        if !tool_calls.is_empty() {
            let calls: Vec<Value> = tool_calls
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let mut c = c.clone();
                    c["index"] = json!(i);
                    c
                })
                .collect();
            fin_delta = json!({ "tool_calls": calls });
        }
        let last = if chat_req {
            json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "delta": fin_delta, "finish_reason": finish }] })
        } else {
            json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "text": "", "logprobs": Value::Null, "finish_reason": finish }] })
        };
        http::sse_send(stream, &last.to_string())?;
        if include_usage {
            http::sse_send(stream, &json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [], "usage": usage }).to_string())?;
        }
        return http::sse_send(stream, "[DONE]");
    }
    let resp = if chat_req {
        let mut msg = json!({ "role": "assistant", "content": parser.content });
        if !parser.reasoning.is_empty() {
            msg["reasoning_content"] = json!(parser.reasoning);
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = json!(tool_calls);
        }
        json!({ "id": id, "object": object, "created": created, "model": app.model, "choices": [{ "index": 0, "message": msg, "finish_reason": finish }], "usage": usage })
    } else {
        let mut text = app.tok.decode(&ids, true).unwrap_or_default();
        if let Some(cut) = stops.iter().filter_map(|s| text.find(s.as_str())).min() {
            text.truncate(cut);
        }
        json!({ "id": id, "object": object, "created": created, "model": app.model, "choices": [{ "index": 0, "text": text, "logprobs": Value::Null, "finish_reason": finish }], "usage": usage })
    };
    http::respond_json(stream, 200, &resp)
}

#[cfg(test)]
mod tests {
    use super::{budget, http, sampling, shown, stop_strings, thinking_alias};
    use serde_json::{json, Value};

    fn generated_response(tok: &tokenizers::Tokenizer, tokens: Vec<u32>, finish: &'static str, chat_req: bool, body: Value) -> (String, Vec<Value>) {
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::AtomicU64;

        let sp = super::Specials::from_tokenizer(tok).unwrap();
        let (engine, jobs) = super::Engine::test_engine();
        let app = super::App { engine, tok: tok.clone(), sp, model: "fixture".into(), next_id: AtomicU64::new(1), boot: 0xab };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        let path = if chat_req { "/v1/chat/completions" } else { "/v1/completions" };
        let request = body.to_string();
        write!(client, "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{request}", request.len()).unwrap();

        let worker = std::thread::spawn(move || {
            let job = jobs.recv().unwrap();
            for token in tokens {
                if job.tx.send(super::Event::Token(token)).is_err() {
                    return;
                }
            }
            let _ = job.tx.send(super::Event::Done { finish });
        });
        let (server, _) = listener.accept().unwrap();
        super::handle(&app, server).unwrap();
        drop(app);
        worker.join().unwrap();

        let mut wire = String::new();
        client.read_to_string(&mut wire).unwrap();
        let (head, data) = wire.split_once("\r\n\r\n").unwrap();
        let events = if body["stream"] == true {
            let (data, done) = data.rsplit_once("data: ").unwrap();
            assert_eq!(done, "[DONE]\n\n");
            data.lines().filter_map(|line| line.strip_prefix("data: ")).map(|event| serde_json::from_str(event).unwrap()).collect()
        } else {
            vec![serde_json::from_str(data).unwrap()]
        };
        (head.lines().next().unwrap().to_string(), events)
    }

    #[test]
    fn tool_frame_http_and_sse() {
        const VALID: &str = r#"{"name":"noop","args":{"x":"中文"}}"#;
        const SECOND: &str = r#"{"name":"second","args":{}}"#;
        const NO_ARGS: &str = r#"{"name":"noop"}"#;
        const BAD_ARGS: &str = r#"{"name":"noop","args":[]}"#;
        const BAD_JSON: &str = r#"{"name":"noop","args":"#;
        let tok = if let Ok(path) = std::env::var("ASTRAL_TEST_TOKENIZER") {
            tokenizers::Tokenizer::from_file(path).unwrap()
        } else {
            let vocab = [
                "[UNK]",
                "<|message_model|>",
                "<|content_text|>",
                "<|content_thinking|>",
                "<|end_message|>",
                "<|end_sampling|>",
                "<|endoftext|>",
                "<|content_invoke_tool_json|>",
                VALID,
                SECOND,
                NO_ARGS,
                BAD_ARGS,
                BAD_JSON,
            ]
            .into_iter()
            .enumerate()
            .map(|(id, text)| (text.to_string(), id as u32))
            .collect();
            tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab).build().unwrap())
        };
        let sp = super::Specials::from_tokenizer(&tok).unwrap();
        let tool = |payload: &str, close: bool| {
            let encoded = tok.encode(payload, false).unwrap();
            [sp.message_model, sp.invoke_tool_json.unwrap()].into_iter().chain(encoded.get_ids().iter().copied()).chain(close.then_some(sp.end_message)).collect::<Vec<_>>()
        };
        let batch = |payload, close| [tool(VALID, true), tool(payload, close)].concat();
        let interrupted = [tool(VALID, false), vec![sp.message_model, sp.end_message]].concat();
        for (name, tokens, finish, expected) in [
            ("valid", batch(SECOND, true), "stop", "tool_calls"),
            ("unclosed", tool(VALID, false), "stop", "invalid_tool_call"),
            ("interrupted", interrupted, "stop", "invalid_tool_call"),
            ("missing args", tool(NO_ARGS, true), "stop", "invalid_tool_call"),
            ("non-object args", tool(BAD_ARGS, true), "stop", "invalid_tool_call"),
            ("mixed", batch(BAD_JSON, true), "stop", "invalid_tool_call"),
            ("truncated", batch(SECOND, false), "length", "length"),
            ("budget exactly at closure", tool(VALID, true), "length", "length"),
        ] {
            for stream in [false, true] {
                let body = json!({ "stream": stream, "messages": [{ "role": "user", "content": "hello" }] });
                let (status, events) = generated_response(&tok, tokens.clone(), finish, true, body);
                let last = events.last().unwrap();
                let choice = &last["choices"][0];
                let field = if stream { "delta" } else { "message" };
                let context = format!("{name}, stream={stream}: {events:?}");
                if expected == "invalid_tool_call" {
                    assert_eq!(last["error"]["type"], "server_error", "{context}");
                    assert_eq!(last["error"]["code"], expected, "{context}");
                    assert!(events.iter().all(|e| e["choices"][0]["finish_reason"].is_null()), "{context}");
                    assert_eq!(status.split_whitespace().nth(1).unwrap(), if stream { "200" } else { "500" }, "{context}");
                } else {
                    assert_eq!(status.split_whitespace().nth(1).unwrap(), "200", "{context}");
                    assert_eq!(choice["finish_reason"], expected, "{context}");
                    if expected == "tool_calls" {
                        let calls = choice[field]["tool_calls"].as_array().unwrap();
                        assert_eq!(calls.len(), 2, "{context}");
                        assert_eq!(calls[0]["id"], "call_ab_1_0", "{context}");
                        assert_eq!(calls[0]["function"]["name"], "noop", "{context}");
                        assert_eq!(calls[0]["function"]["arguments"], r#"{"x":"中文"}"#, "{context}");
                        assert_eq!(calls[1]["function"]["name"], "second", "{context}");
                        assert_eq!(calls[1]["function"]["arguments"], "{}", "{context}");
                        assert_eq!(calls[1]["index"], if stream { json!(1) } else { Value::Null }, "{context}");
                    }
                }
                if expected != "tool_calls" {
                    assert!(events.iter().all(|e| e["choices"][0][field]["tool_calls"].is_null()), "{context}");
                    assert!(events.iter().all(|e| e["choices"][0][field]["content"].as_str().unwrap_or_default().is_empty()), "{context}");
                }
            }
        }
    }

    /// T59: null is absent (it must not shadow the other field); anything else must be a positive integer.
    #[test]
    fn output_budget() {
        assert_eq!(budget(&json!({})), Ok(None));
        assert_eq!(budget(&json!({"max_completion_tokens": null, "max_tokens": 7})), Ok(Some(7)));
        assert_eq!(budget(&json!({"max_completion_tokens": 5, "max_tokens": 7})), Ok(Some(5)));
        for bad in [json!(0), json!(-1), json!(1.5), json!("8"), json!(true)] {
            assert!(budget(&json!({ "max_tokens": bad })).is_err(), "{bad}");
            assert!(budget(&json!({ "max_completion_tokens": bad, "max_tokens": 7 })).is_err(), "{bad}");
        }
    }

    #[test]
    fn stop_field() {
        assert_eq!(stop_strings(&json!({ "stop": ["a", "", "b"] })), Ok(vec!["a".to_string(), "b".to_string()]));
        assert_eq!(stop_strings(&json!({ "stop": null })), Ok(vec![]));
        assert!(stop_strings(&json!({ "stop": 3 })).is_err() && stop_strings(&json!({ "stop": ["a", 1] })).is_err());
    }

    /// T59: whatever the chunking, the streamed text is the text before the first stop string, with no part of it.
    #[test]
    fn stop_prefix_is_held_back() {
        let stops = vec!["END".to_string(), "\n\n".to_string(), "停止".to_string()];
        for (text, want) in [("abcENDxyz", "abc"), ("aEEND", "aE"), ("a\nb\n\nc", "a\nb"), ("好停停止x", "好停"), ("abcEN", "abcEN"), ("a\n", "a\n")] {
            let chars: Vec<char> = text.chars().collect();
            for size in 1..=chars.len() {
                let (mut full, mut out, mut sent, mut found) = (String::new(), String::new(), 0, false);
                for c in chars.chunks(size) {
                    full.extend(c);
                    let (end, f) = shown(&full, &stops);
                    out.push_str(&full[sent..end]);
                    (sent, found) = (end, f);
                    if f {
                        break;
                    }
                }
                if !found {
                    out.push_str(&full[sent..]);
                }
                assert_eq!(out, want, "{text} in chunks of {size}");
            }
        }
    }

    /// T59: a closed client is noticed; a connected silent one is not mistaken for it.
    #[test]
    fn client_disconnect() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let c = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (s, _) = l.accept().unwrap();
        assert!(!http::client_gone(&s));
        drop(c);
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(http::client_gone(&s));
    }

    fn eff(body: Value) -> Result<Option<Value>, String> {
        let e = body.get("reasoning_effort").or_else(|| body.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")));
        thinking_alias(&body, e)
    }

    #[test]
    fn enable_thinking_alias() {
        assert_eq!(eff(json!({})).unwrap(), None);
        assert_eq!(eff(json!({"enable_thinking": false})).unwrap(), Some(json!("none")));
        assert_eq!(eff(json!({"chat_template_kwargs": {"enable_thinking": false}})).unwrap(), Some(json!("none")));
        assert_eq!(eff(json!({"enable_thinking": true})).unwrap(), None);
        assert_eq!(eff(json!({"reasoning_effort": "high", "enable_thinking": false})).unwrap(), Some(json!("high")));
        assert_eq!(eff(json!({"reasoning_effort": "none", "enable_thinking": true})).unwrap(), Some(json!("none")));
        assert_eq!(eff(json!({"reasoning_effort": null, "enable_thinking": false})).unwrap(), Some(json!("none")));
        assert_eq!(eff(json!({"enable_thinking": true, "chat_template_kwargs": {"enable_thinking": false}})).unwrap(), None);
        assert!(eff(json!({"enable_thinking": "false"})).is_err());
    }

    #[test]
    fn sampling_parameters() {
        let s = |b: Value| sampling(&b, || 7);
        assert_eq!(s(json!({})).unwrap(), None);
        assert_eq!(s(json!({"temperature": 0, "top_p": 0.5, "seed": 1})).unwrap(), None);
        assert_eq!(s(json!({"temperature": null})).unwrap(), None);
        assert_eq!(s(json!({"temperature": 1, "top_p": 0})).unwrap(), None);
        assert_eq!(s(json!({"temperature": 0.5})).unwrap(), Some((0.5, 1.0, 7)));
        assert_eq!(s(json!({"temperature": 1, "top_p": 0.5, "seed": -1})).unwrap(), Some((1.0, 0.5, u64::MAX)));
        for b in [json!({"temperature": -0.1}), json!({"temperature": 2.5}), json!({"temperature": "1"}), json!({"top_p": 1.1}), json!({"seed": 1.5})] {
            assert!(s(b).is_err());
        }
    }
}
