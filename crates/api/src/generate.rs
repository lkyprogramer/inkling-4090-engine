// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `/v1/completions` and `/v1/chat/completions`: a request from its job to its answer.

use super::*;

/// How often a running request checks that its client is still connected.
pub(super) const CLIENT_CHECK: Duration = Duration::from_millis(250);

impl App {
    // A permutation of the whole reserved number, with a different origin after a restart.
    pub(super) fn default_seed(&self, n: u64) -> u64 {
        self.boot ^ n.rotate_left(40)
    }

    pub(super) fn reserve_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// The `x-request-id` of a request that came without one.
    pub(super) fn mint_request_id(&self) -> String {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        format!("req_{:x}_{}", self.boot, SEQ.fetch_add(1, Ordering::Relaxed))
    }
}

/// Cancel queued work when the client handler exits.
pub(super) struct CancelOnDrop(pub(super) Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Start the output limit at the first received token, excluding queueing and prefill.
#[derive(Default, Clone, Copy)]
pub(super) struct OutputClock {
    pub(super) first: Option<Instant>,
    pub(super) limit: Option<Duration>,
}

impl OutputClock {
    pub(super) fn remaining(&self, poll: Duration) -> Duration {
        match (self.first, self.limit) {
            (Some(start), Some(limit)) => poll.min(limit.saturating_sub(start.elapsed())),
            _ => poll,
        }
    }

    pub(super) fn receive(&mut self, rx: &mpsc::Receiver<Event>, halt: &AtomicBool, poll: Duration) -> std::result::Result<Event, mpsc::RecvTimeoutError> {
        let event = rx.recv_timeout(self.remaining(poll));
        if matches!(event, Ok(Event::Token(_))) {
            self.first.get_or_insert_with(Instant::now);
        }
        if !self.expired() {
            return event;
        }
        // A late Done may supply cache accounting, never a new finish reason.
        // Give a silent worker one bounded chance to acknowledge the halt.
        halt.store(true, Ordering::Relaxed);
        let cached = match event {
            Ok(Event::Done { cached, .. }) => cached,
            Ok(Event::Token(_)) | Err(mpsc::RecvTimeoutError::Timeout) => {
                let ack = Self { first: Some(Instant::now()), limit: Some(Duration::from_millis(100)) };
                halted(rx, &ack, || false).unwrap_or_default()
            }
            _ => 0,
        };
        Ok(Event::Done { finish: "length", cached })
    }

    pub(super) fn expired(&self) -> bool {
        self.remaining(CLIENT_CHECK).is_zero()
    }
}

/// Allow up to one second for stop-string cache accounting, within the output limit.
/// A silent worker contributes zero cached tokens. A disconnected client ends the handler.
pub(super) fn halted(rx: &mpsc::Receiver<Event>, clock: &OutputClock, mut gone: impl FnMut() -> bool) -> Option<usize> {
    let start = Instant::now();
    let mut checked = start;
    loop {
        let wait = clock.remaining(CLIENT_CHECK.min(Duration::from_secs(1).saturating_sub(start.elapsed())));
        if wait.is_zero() {
            return Some(0);
        }
        match rx.recv_timeout(wait) {
            Ok(Event::Done { cached, .. }) => return Some(cached),
            Ok(Event::Error(_)) | Err(mpsc::RecvTimeoutError::Disconnected) => return Some(0),
            Ok(Event::Token(_)) | Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        if checked.elapsed() >= CLIENT_CHECK {
            if gone() {
                return None;
            }
            checked = Instant::now();
        }
    }
}

/// `/v1/completions` (`chat_req = false`) and `/v1/chat/completions`.
pub(super) fn generate(app: &App, stream: &mut TcpStream, whole: Body, chat_req: bool, caller: Caller, cors: Option<&str>, started: Instant) -> std::io::Result<RequestOutcome> {
    let t_prompt = std::time::Instant::now();
    let fail_api = |stream: &mut TcpStream, err: ApiErr, req_id: Option<String>| -> std::io::Result<RequestOutcome> {
        err.respond(stream, cors)?;
        Ok(RequestOutcome::from_api_err(&err, req_id))
    };
    let body = &whole.json;
    let Some(o) = body.as_object() else {
        return fail_api(stream, ApiErr::bad("body", "the request body must be a JSON object"), None);
    };
    // One model is served: a request that names none, or another, is answered by it (the answer carries the served id).
    if let Some(v) = o.get("model").filter(|v| !v.is_null() && !v.is_string()) {
        return fail_api(stream, ApiErr::bad("model", format!("model must be a string, got {v}")), None);
    }
    if let Err(e) = error::validate_openai_params(o, chat_req) {
        return fail_api(stream, e, None);
    }
    let salt = match caller.salt(o) {
        Ok(s) => s,
        Err(e) => return fail_api(stream, e, None),
    };
    let speculative_flag = match error::opt_bool(o, "speculative", "speculative", true) {
        Ok(b) => b,
        Err(e) => return fail_api(stream, e, None),
    };
    let ignore_eos = match error::opt_bool(o, "ignore_eos", "ignore_eos", false) {
        Ok(b) => b,
        Err(e) => return fail_api(stream, e, None),
    };
    if ignore_eos && !app.limits.ignore_eos {
        return fail_api(stream, ApiErr::unsupported("ignore_eos", "ignore_eos is turned off on this server"), None);
    }
    let streaming = match error::opt_bool(o, "stream", "stream", false) {
        Ok(b) => b,
        Err(e) => return fail_api(stream, e, None),
    };
    let include_usage = match o.get("stream_options") {
        None | Some(Value::Null) => false,
        Some(Value::Object(so)) => match error::opt_bool(so, "include_usage", "stream_options.include_usage", false) {
            Ok(b) => b,
            Err(e) => return fail_api(stream, e, None),
        },
        Some(v) => return fail_api(stream, ApiErr::bad("stream_options", format!("stream_options must be an object, got {v}")), None),
    };
    let asked_think = match &app.proto {
        Proto::Qwen4(_) if chat_req => match error::parse_think_budget(body) {
            Ok(asked) => asked,
            Err(e) => return fail_api(stream, e, None),
        },
        _ => None,
    };
    let PreparedPrompt { ids: prompt, anchors, qwen4: qwen4_opt } = match prompt_ids_anchored(app, body, chat_req, salt) {
        Ok(p) => p,
        Err(e) => return fail_api(stream, e, None),
    };
    let cap = app.engine.capacity as usize;
    // v3.0.464 (ASTRAL_Q4_DEFAULT_SAMPLING=1): a Qwen4 chat request's absent sampling fields take the release's values, as in
    // /v1/responses (an explicit temperature 0 stays greedy); /v1/completions keeps greedy decoding as its default.
    let (filled_body, filled) = if chat_req && matches!(app.proto, Proto::Qwen4(_)) && default_sampling() {
        let (s, n) = responses::release_sampling(|k| body.get(k));
        (Some(s), n)
    } else {
        (None, 0)
    };
    let sbody = filled_body.as_ref().unwrap_or(body);
    let n = app.reserve_id();
    let sampling = match error::parse_sampling(sbody, || app.default_seed(n)) {
        Ok(s) => s,
        Err(e) => return fail_api(stream, e, None),
    };
    let top_k = match error::parse_top_k(sbody) {
        Ok(k) if k > 0 && sampling.is_some() && matches!(app.proto, Proto::Inkling(_)) => {
            return fail_api(stream, ApiErr::bad("top_k", "Inkling does not support top_k sampling".to_string()), None);
        }
        Ok(k) => k,
        Err(e) => return fail_api(stream, e, None),
    };
    // Q4-21 (audit F6): a sampled Qwen4 request runs plain (no speculative rounds, so no room for them) unless
    // ASTRAL_Q4_SPEC_SAMPLE=1.
    let spec_sampled = astral_core::settings::var_os("ASTRAL_Q4_SPEC_SAMPLE").is_some_and(|v| v == "1");
    let speculative = speculative_flag && !(matches!(app.proto, Proto::Qwen4(_)) && sampling.is_some() && !spec_sampled);
    let (use_draft, room) = app.engine.request_room(prompt.len(), speculative);
    if room == 0 {
        let param = if chat_req { "messages" } else { "prompt" };
        return fail_api(stream, ApiErr::new(400, "context_length_exceeded", Some(param), format!("prompt of {} tokens exceeds the context window of {cap} tokens", prompt.len())), None);
    }
    let asked = match budget_param(body) {
        Ok(m) => m,
        Err(e) => return fail_api(stream, e, None),
    };
    // ASTRAL_CLAMP_MAX_TOKENS=1: an output budget past the room is cut to it (the answer may end with "length").
    let clamp = astral_core::settings::var_os("ASTRAL_CLAMP_MAX_TOKENS").is_some_and(|v| v == "1");
    let max_tokens = match fit_budget(asked.map(|(_, m)| m), room, chat_req, clamp, prompt.len()) {
        Ok(m) => m.min(app.limits.max_output),
        Err(e) => return fail_api(stream, ApiErr::new(400, "context_length_exceeded", Some(asked.map_or("max_tokens", |(k, _)| k)), e), None),
    };
    let stops = match stop_strings(body) {
        Ok(s) => s,
        Err(e) => return fail_api(stream, ApiErr::bad("stop", e), None),
    };
    let mut parser = match &app.proto {
        Proto::Inkling(ic) => Parser::Inkling(ic.parser()),
        Proto::Qwen4(q) => {
            let opt = qwen4_opt.unwrap_or(qwen4chat::Options { effort: qwen4chat::Effort::High, preserve_thinking: true });
            Parser::Qwen4(q.parser(opt, body.get("tools")).given(body.get("messages")))
        }
    };
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(cancel.clone());
    let halt = Arc::new(AtomicBool::new(false));
    let id = format!("{}-{n}", if chat_req { "chatcmpl" } else { "cmpl" });
    let trace = app.engine.request_trace(app.boot, &id);
    // Q4-21 (P-E): the time the template and the tokenizer took, before the job is queued.
    let prompt_ms = t_prompt.elapsed().as_secs_f64() * 1e3;
    // v3.0.465: the thinking budget of a Qwen4 chat request.
    let think = match &app.proto {
        Proto::Qwen4(q) if chat_req => match think_budget(q, asked_think, &prompt) {
            Ok(t) => t,
            Err(e) => return fail_api(stream, ApiErr::new(500, "server_error", None, e), Some(id)),
        },
        _ => None,
    };
    let names = match &app.proto {
        Proto::Qwen4(q) if chat_req => q.tool_names(qwen4chat::declared_tool_names(body.get("tools")).into_iter()),
        _ => None,
    };
    // The request is read: nothing of it is held while it waits and runs.
    drop(whole);
    let (class, marks, queued, yields) = Job::sched(caller.class, &prompt, salt);
    let job = Job {
        prompt: prompt.clone(),
        max_tokens,
        stop_ids: if ignore_eos { Vec::new() } else { app.proto.stop_ids() },
        use_draft,
        sampling,
        top_k,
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
        return fail_api(stream, submit_error_to_api_err(e), Some(id));
    }
    app.metrics.add_prompt_tokens(prompt.len() as u64);
    if let Some(t) = &trace {
        t.record("request_prompt", json!({ "prompt_ms": prompt_ms, "prompt_tokens": prompt.len(), "subagent": caller.subagent, "sampling_filled": filled }));
    }
    let created = now();
    let object = if chat_req { "chat.completion" } else { "text_completion" };
    let chunk_object = if chat_req { "chat.completion.chunk" } else { "text_completion" };
    if streaming {
        if http::sse_start_with_cors(stream, cors).is_err() {
            return Ok(RequestOutcome::disconnected(streaming, Some(id)));
        }
        if chat_req {
            let first = json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "" }, "finish_reason": Value::Null }] });
            if http::sse_send(stream, &first.to_string()).is_err() {
                return Ok(RequestOutcome::disconnected(streaming, Some(id)));
            }
        }
    }
    let mut pending = http::PendingResponse::new(streaming, cors);
    let mut decoder = chat::TokenDecoder::default();
    let mut completion = String::new();
    let mut completion_tokens = 0;
    let mut reasoning_tokens = 0usize;
    let mut finish = "length";
    let mut stop_matched = false;
    let mut cached = 0usize;
    let mut sent_content = 0usize;
    let mut sent_reasoning = 0usize;
    let mut checked = Instant::now();
    let mut last_sent = Instant::now();
    let mut first_token_at: Option<Instant> = None;
    let mut last_token_at: Option<Instant> = None;
    let mut live = http::EventStream::new(stream, streaming, app.limits.time, &halt)?;
    let mut error: Option<String> = None;
    let send_delta = |live: &mut http::EventStream, last_sent: &mut Instant, part: Part, text: &str| {
        if !streaming || text.is_empty() {
            return Ok(());
        }
        let choice = if chat_req {
            let delta = if part == Part::Reasoning { json!({ "reasoning_content": text }) } else { json!({ "content": text }) };
            json!({ "index": 0, "delta": delta, "finish_reason": Value::Null })
        } else {
            json!({ "index": 0, "text": text, "logprobs": Value::Null, "finish_reason": Value::Null })
        };
        let res = live.data(&json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [choice] }).to_string());
        if res.is_ok() {
            *last_sent = Instant::now();
        }
        res
    };
    loop {
        let ev = live.clock.receive(&rx, &halt, CLIENT_CHECK.min(app.keepalive));
        if checked.elapsed() >= CLIENT_CHECK {
            if live.disconnected(&mut pending) {
                return Ok(RequestOutcome::disconnected(streaming, Some(id)));
            }
            checked = Instant::now();
        }
        if streaming && last_sent.elapsed() >= app.keepalive {
            let res = if chat_req {
                let keepalive = json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "delta": {}, "finish_reason": Value::Null }] });
                live.data(&keepalive.to_string())
            } else {
                live.keepalive()
            };
            if res.is_err() {
                return Ok(RequestOutcome::disconnected(streaming, Some(id)));
            }
            last_sent = Instant::now();
        }
        let token = match ev {
            Ok(Event::Token(t)) => {
                completion_tokens += 1;
                app.metrics.add_generation_tokens(1);
                let now = Instant::now();
                if first_token_at.is_none() {
                    first_token_at = Some(now);
                    app.metrics.observe_ttft(now.saturating_duration_since(started));
                } else if let Some(prev) = last_token_at {
                    app.metrics.observe_tpot(now.saturating_duration_since(prev));
                }
                last_token_at = Some(now);
                if chat_req && parser.in_reasoning(t) {
                    reasoning_tokens += 1;
                }
                Some(t)
            }
            Ok(Event::Done { finish: f, cached: c }) => {
                finish = f;
                cached = c.min(prompt.len());
                None
            }
            Ok(Event::Error(e)) => {
                error = Some(e);
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            // Q4-21 (audit F6): the worker dropped the request without Done or Error (it died): an error, not a normal end.
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                error = Some("the engine worker stopped before finishing the request".into());
                break;
            }
        };
        let delta = if chat_req {
            match token {
                Some(t) => parser.push(t, &app.tok),
                None => parser.finish(&app.tok),
            }
        } else {
            let text = match token {
                Some(t) => decoder.push(t, &app.tok),
                None => decoder.finish(&app.tok),
            };
            text.map(|text| (Part::Content, text))
        };
        if let Some((part, delta)) = delta {
            if matches!(part, Part::Content | Part::Reasoning) {
                if chat_req && part == Part::Content && sent_reasoning < parser.reasoning().len() {
                    let r = parser.reasoning();
                    if send_delta(&mut live, &mut last_sent, Part::Reasoning, &r[sent_reasoning..]).is_err() {
                        return Ok(RequestOutcome::disconnected(streaming, Some(id)));
                    }
                    sent_reasoning = r.len();
                }
                let (full, sent) = if part == Part::Reasoning {
                    (parser.reasoning_mut(), &mut sent_reasoning)
                } else if chat_req {
                    (parser.content_mut(), &mut sent_content)
                } else {
                    completion.push_str(&delta);
                    (&mut completion, &mut sent_content)
                };
                // Previously released bytes cannot start a stop string. Search just the
                // pending suffix and this delta, and keep any new partial match for later.
                let (size, stopped) = shown(&full[*sent..], &stops);
                let end = *sent + size;
                if send_delta(&mut live, &mut last_sent, part, &full[*sent..end]).is_err() {
                    // Client gone: dropping rx cancels the request.
                    return Ok(RequestOutcome::disconnected(streaming, Some(id)));
                }
                *sent = end;
                if stopped {
                    full.truncate(end);
                    stop_matched = true;
                    finish = "stop";
                    if token.is_some() {
                        halt.store(true, Ordering::Relaxed);
                        let clock = live.clock;
                        let Some(c) = halted(&rx, &clock, || live.disconnected(&mut pending)) else { return Ok(RequestOutcome::disconnected(streaming, Some(id))) };
                        cached = c.min(prompt.len());
                    }
                    break;
                }
            } else if send_delta(&mut live, &mut last_sent, part, &delta).is_err() {
                return Ok(RequestOutcome::disconnected(streaming, Some(id)));
            }
        }
        if token.is_none() {
            break;
        }
    }
    if let Some(e) = error {
        let err = ApiErr::new(500, "server_error", None, e);
        if streaming {
            if live.data(&err.body().to_string()).is_err() || live.data("[DONE]").is_err() {
                return Ok(RequestOutcome::disconnected(streaming, Some(id)));
            }
            return Ok(RequestOutcome::stream(obs::StreamOutcome::ServerError, Some(id)));
        }
        err.respond_pending(&pending, live.raw)?;
        return Ok(RequestOutcome::from_api_err(&err, Some(id)));
    }
    let tool_calls = if chat_req && finish == "stop" && !stop_matched {
        match parser.tool_calls(&format!("{:x}_{n}", app.boot)) {
            Ok(calls) => calls,
            Err(message) => {
                let error = ApiErr::new(500, "invalid_tool_call", None, malformed_call(&message)).body();
                if streaming {
                    if live.data(&error.to_string()).is_err() || live.data("[DONE]").is_err() {
                        return Ok(RequestOutcome::disconnected(streaming, Some(id)));
                    }
                    return Ok(RequestOutcome::stream(obs::StreamOutcome::InvalidToolCall, Some(id)));
                }
                pending.respond_json(live.raw, 500, &error)?;
                return Ok(RequestOutcome::error(500, "invalid_tool_call", Some(id)));
            }
        }
    } else {
        // A length-limited or stop-sequence-halted answer may end before the model finishes a tool call.
        Vec::new()
    };
    if !tool_calls.is_empty() {
        finish = "tool_calls";
    }
    // `cached_tokens` (OpenAI's field, read by clients such as pi as cache reads) is the prompt prefix the engine reused.
    let mut usage = json!({
        "prompt_tokens": prompt.len(), "completion_tokens": completion_tokens, "total_tokens": prompt.len() + completion_tokens,
        "prompt_tokens_details": { "cached_tokens": cached },
    });
    // Part of `completion_tokens`, counted as the Responses API does: without the marker that ends the reasoning.
    if chat_req {
        usage["completion_tokens_details"] = json!({ "reasoning_tokens": reasoning_tokens });
    }
    if streaming {
        // Release any pending suffixes once generation ends without completing a stop string.
        if chat_req && sent_reasoning < parser.reasoning().len() && send_delta(&mut live, &mut last_sent, Part::Reasoning, &parser.reasoning()[sent_reasoning..]).is_err() {
            return Ok(RequestOutcome::disconnected(streaming, Some(id)));
        }
        let full: &str = if chat_req { parser.content() } else { &completion };
        if send_delta(&mut live, &mut last_sent, Part::Content, &full[sent_content..]).is_err() {
            return Ok(RequestOutcome::disconnected(streaming, Some(id)));
        }
        if chat_req && !tool_calls.is_empty() {
            let calls: Vec<Value> = tool_calls
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let mut c = c.clone();
                    c["index"] = json!(i);
                    c
                })
                .collect();
            let tool_chunk =
                json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "delta": { "tool_calls": calls }, "finish_reason": Value::Null }] });
            if live.data(&tool_chunk.to_string()).is_err() {
                return Ok(RequestOutcome::disconnected(streaming, Some(id)));
            }
        }
        let last = if chat_req {
            json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "delta": {}, "finish_reason": finish }] })
        } else {
            json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [{ "index": 0, "text": "", "logprobs": Value::Null, "finish_reason": finish }] })
        };
        if live.data(&last.to_string()).is_err() {
            return Ok(RequestOutcome::disconnected(streaming, Some(id)));
        }
        if include_usage && live.data(&json!({ "id": id, "object": chunk_object, "created": created, "model": app.model, "choices": [], "usage": usage }).to_string()).is_err() {
            return Ok(RequestOutcome::disconnected(streaming, Some(id)));
        }
        if live.data("[DONE]").is_err() {
            return Ok(RequestOutcome::disconnected(streaming, Some(id)));
        }
        app.metrics.observe_e2e(started.elapsed());
        return Ok(RequestOutcome::stream(obs::StreamOutcome::Completed, Some(id)));
    }
    let resp = if chat_req {
        let mut msg = json!({ "role": "assistant", "content": parser.content() });
        if !parser.reasoning().is_empty() {
            msg["reasoning_content"] = json!(parser.reasoning());
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = json!(tool_calls);
        }
        json!({ "id": id, "object": object, "created": created, "model": app.model, "choices": [{ "index": 0, "message": msg, "finish_reason": finish }], "usage": usage })
    } else {
        json!({ "id": id, "object": object, "created": created, "model": app.model, "choices": [{ "index": 0, "text": completion, "logprobs": Value::Null, "finish_reason": finish }], "usage": usage })
    };
    pending.respond_json(live.raw, 200, &resp)?;
    app.metrics.observe_e2e(started.elapsed());
    Ok(RequestOutcome::ok(200, Some(id)))
}
