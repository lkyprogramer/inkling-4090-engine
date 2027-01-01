// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The listener, its connections and the dispatch of their requests.

use super::*;

/// Connections served at once beyond the queued requests (the running one, health checks, tokenize).
pub(super) const SPARE_CONNECTIONS: usize = 32;
/// Slots beside all others for fast `/health`, `/ready`, and `/metrics` probes when the open or the pre-request reading connections are at their limit.
pub(super) const FAST_PROBE_CONNECTIONS: usize = 8;
/// Maximum concurrent connections in the normal pre-request reading phase (strictly below the global connection limit).
pub(super) const MAX_HEAD_READERS: usize = SPARE_CONNECTIONS - FAST_PROBE_CONNECTIONS;
/// Request bodies read at once: apart from the heads, so slow bodies do not keep new requests out.
pub(super) const MAX_BODY_READERS: usize = MAX_HEAD_READERS;
/// How long an answer on the fast-probe lane may take to be written.
pub(super) const FAST_WRITE_TIME: Duration = Duration::from_secs(1);
/// Short head/body timeout applied on the reserved fast-probe lane so idle sockets cannot hold reserved slots.
pub(super) const FAST_HEAD_READ_TIME: Duration = Duration::from_millis(250);

/// Idle read timeout between consecutive requests on a persistent HTTP/1.1 keep-alive connection.
pub(super) const KEEP_ALIVE_IDLE_TIME: Duration = Duration::from_secs(5);
/// Maximum number of requests served on a single persistent HTTP/1.1 keep-alive connection.
pub(super) const MAX_KEEP_ALIVE_REQUESTS: usize = 100;

/// A counted slot, given back when its holder ends (or its thread is never started).
pub(super) struct Slot(pub(super) Arc<AtomicUsize>);

impl Slot {
    pub(super) fn try_acquire(counter: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        if counter.fetch_add(1, Ordering::Relaxed) >= limit {
            counter.fetch_sub(1, Ordering::Relaxed);
            return None;
        }
        Some(Self(counter.clone()))
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy)]
pub(super) struct ListenLimits {
    pub(super) open: usize,
    pub(super) reading: usize,
    pub(super) bodies: usize,
    pub(super) fast_reading: usize,
    pub(super) head_time: Duration,
    pub(super) body_time: Duration,
    pub(super) fast_head_time: Duration,
}

impl ListenLimits {
    pub(super) fn for_queue(queue: usize) -> Self {
        let open = queue.saturating_add(SPARE_CONNECTIONS);
        let reading = MAX_HEAD_READERS.min(open.saturating_sub(1));
        Self { open, reading, bodies: MAX_BODY_READERS, fast_reading: FAST_PROBE_CONNECTIONS, head_time: http::HEAD_READ_TIME, body_time: http::READ_TIME, fast_head_time: FAST_HEAD_READ_TIME }
    }
}

#[derive(Default)]
pub(super) struct ListenCounters {
    pub(super) open: Arc<AtomicUsize>,
    pub(super) reading: Arc<AtomicUsize>,
    pub(super) bodies: Arc<AtomicUsize>,
    pub(super) fast_reading: Arc<AtomicUsize>,
}

impl ListenCounters {
    pub(super) fn for_app(app: &App) -> Self {
        Self { open: app.metrics.open_connections.clone(), reading: Arc::default(), bodies: Arc::default(), fast_reading: app.metrics.fast_connections.clone() }
    }
}

/// What a connection holds while its request is read, and how long that may take.
pub(super) struct Lane {
    /// The slot among the head readers, until the head is in.
    pub(super) head: Option<Slot>,
    /// The head readers counter and limit, to re-acquire before a follow-up keep-alive request.
    pub(super) reading: Option<(Arc<AtomicUsize>, usize)>,
    /// The body readers and their limit.
    pub(super) bodies: Option<(Arc<AtomicUsize>, usize)>,
    pub(super) head_time: Duration,
    pub(super) body_time: Duration,
    /// Idle read timeout between keep-alive requests.
    pub(super) idle_time: Duration,
    /// Maximum requests served on this connection (1 disables keep-alive).
    pub(super) max_requests: usize,
    /// A reserved slot: probes only, held until they are answered.
    pub(super) fast: Option<Slot>,
}

pub(super) fn reject_busy(app: &App, stream: &mut TcpStream) {
    let started = Instant::now();
    // Answered non-blockingly on the accepting thread so stalled clients or slow stderr never block accept().
    http::write_busy_nonblocking(stream, OVERLOAD_RETRY_AFTER_SECS, "server busy: too many connections");
    app.metrics.record_http_request(obs::Route::Unknown, 503);
    app.logger.log(obs::HttpLogEntry::new("-", "-", 503, started.elapsed(), Some("server_is_overloaded"), None, None));
}

#[derive(Default)]
pub(super) struct HttpTracker {
    pub(super) active: Mutex<usize>,
    pub(super) idle: Condvar,
}

pub(super) struct HttpGuard(pub(super) Arc<HttpTracker>);

impl Drop for HttpGuard {
    fn drop(&mut self) {
        let mut active = self.0.active.lock().unwrap();
        *active = active.saturating_sub(1);
        if *active == 0 {
            self.0.idle.notify_all();
        }
    }
}

impl HttpTracker {
    pub(super) fn enter(self: &Arc<Self>) -> HttpGuard {
        *self.active.lock().unwrap() += 1;
        HttpGuard(self.clone())
    }

    pub(super) fn wait_until(&self, deadline: Instant) -> usize {
        let mut active = self.active.lock().unwrap();
        while *active > 0 {
            let now = Instant::now();
            if now >= deadline {
                return *active;
            }
            active = self.idle.wait_timeout(active, deadline - now).unwrap().0;
        }
        0
    }
}

#[cfg(test)]
pub(super) fn serve_listener(app: Arc<App>, listener: TcpListener, limits: ListenLimits, counters: &ListenCounters, stop: Option<Arc<AtomicBool>>) {
    let _ = serve_listener_with_timeout(app, listener, limits, counters, stop, DEFAULT_SHUTDOWN_TIMEOUT);
}

pub(super) fn serve_listener_with_timeout(app: Arc<App>, listener: TcpListener, limits: ListenLimits, counters: &ListenCounters, stop: Option<Arc<AtomicBool>>, shutdown_timeout: Duration) -> Instant {
    let tracker = Arc::new(HttpTracker::default());
    if !stop.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire)) {
        for conn in listener.incoming() {
            if stop.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire)) {
                break;
            }
            let Ok(mut stream) = conn else { continue };
            let Ok(peer) = stream.peer_addr() else { continue };
            let normal = Slot::try_acquire(&counters.open, limits.open).and_then(|open| {
                let head = Slot::try_acquire(&counters.reading, limits.reading)?;
                let reads = app.limits.client_reads.take(peer.ip())?;
                Some((open, head, reads))
            });
            let (open_slot, reads, lane) = if let Some((open, head, reads)) = normal {
                let reading = Some((counters.reading.clone(), limits.reading));
                let bodies = Some((counters.bodies.clone(), limits.bodies));
                let idle_time = limits.head_time.min(KEEP_ALIVE_IDLE_TIME);
                (
                    Some(open),
                    Some(reads),
                    Lane { head: Some(head), reading, bodies, head_time: limits.head_time, body_time: limits.body_time, idle_time, max_requests: MAX_KEEP_ALIVE_REQUESTS, fast: None },
                )
            } else if let Some(fast) = Slot::try_acquire(&counters.fast_reading, limits.fast_reading) {
                (
                    None,
                    None,
                    Lane {
                        head: None,
                        reading: None,
                        bodies: None,
                        head_time: limits.fast_head_time,
                        body_time: limits.fast_head_time,
                        idle_time: limits.fast_head_time,
                        max_requests: 1,
                        fast: Some(fast),
                    },
                )
            } else {
                reject_busy(&app, &mut stream);
                continue;
            };
            let app = app.clone();
            let guard = tracker.enter();
            let _ = std::thread::Builder::new().name("astral-http".into()).spawn(move || {
                let _guard = guard;
                let _open_slot = open_slot;
                let _ = handle_connection(&app, stream, lane, reads);
            });
        }
    }
    drop(listener);
    let deadline = Instant::now() + shutdown_timeout;
    app.engine.begin_drain();
    app.engine.set_shutdown_deadline(deadline);
    let remaining = tracker.wait_until(deadline);
    if remaining > 0 {
        eprintln!("astral: shutdown timeout ({:.1}s) expired with {remaining} active HTTP handler(s); cancelling remaining work", shutdown_timeout.as_secs_f64());
        app.engine.cancel_all();
        let unwind = Duration::from_millis(200).min(shutdown_timeout.max(Duration::from_millis(20)));
        let _ = tracker.wait_until(Instant::now() + unwind);
    }
    deadline
}

pub(super) fn bind_listener(host: &str, port: u16) -> Result<(TcpListener, SocketAddr)> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| AstralError::Invalid(format!("bind {addr}: {e}")))?;
    let bound = listener.local_addr().map_err(|e| AstralError::Invalid(format!("local_addr {addr}: {e}")))?;
    Ok((listener, bound))
}

pub(super) fn startup_url(bound: SocketAddr) -> String {
    format!("http://{bound}")
}

pub(super) fn non_loopback_warnings(addr: &str, local: std::io::Result<std::net::SocketAddr>, trust_auth_client_key: bool) -> Vec<String> {
    if !local.is_ok_and(|a| !a.ip().is_loopback()) {
        return Vec::new();
    }
    let mut warnings = vec![format!("astral: warning: {addr} can be reached from other machines, and this server asks no one for a password or key")];
    if trust_auth_client_key {
        warnings.push(format!(
            "astral: warning: ASTRAL_TRUST_AUTH_CLIENT_KEY=1 is set while listening on non-loopback address {addr}; unauthenticated clients can bypass ASTRAL_CLIENT_REQUESTS by rotating Authorization headers unless an authenticating gateway restricts access"
        ));
    }
    warnings
}

pub(super) fn listen(app: App, host: &str, port: u16, queue: usize, what: &str, shutdown: Arc<Shutdown>, shutdown_timeout: Duration) -> Result<()> {
    let app = Arc::new(app);
    if shutdown.is_requested() {
        app.engine.begin_drain();
        let deadline = Instant::now() + shutdown_timeout;
        app.engine.set_shutdown_deadline(deadline);
        app.engine.shutdown(deadline);
        return Ok(());
    }
    let (listener, bound) = bind_listener(host, port)?;
    eprintln!("astral: serving {} on {} (context {}, {what})", app.model, startup_url(bound), app.engine.capacity);
    for warning in non_loopback_warnings(&bound.to_string(), Ok(bound), app.limits.trust_auth_client_key) {
        eprintln!("{warning}");
    }
    shutdown.attach(app.engine.clone(), wake_addr(bound));
    let counters = ListenCounters::for_app(&app);
    let deadline = serve_listener_with_timeout(app.clone(), listener, ListenLimits::for_queue(queue), &counters, Some(shutdown.stop_flag()), shutdown_timeout);
    shutdown.detach();
    app.engine.shutdown(deadline);
    drop(app);
    Ok(())
}

/// How long a write may wait for a client that does not read before the client counts as gone.
pub(super) const WRITE_TIME: Duration = Duration::from_secs(120);

#[cfg(test)]
pub(super) fn handle(app: &App, stream: TcpStream) -> std::io::Result<()> {
    let lane = Lane { head: None, reading: None, bodies: None, head_time: http::HEAD_READ_TIME, body_time: http::READ_TIME, idle_time: KEEP_ALIVE_IDLE_TIME, max_requests: 1, fast: None };
    handle_connection(app, stream, lane, None)
}

pub(super) fn respond_health(app: &App, stream: &mut TcpStream, cors: Option<&str>) -> std::io::Result<RequestOutcome> {
    if !app.engine.running() {
        http::respond_error_typed(stream, 503, "engine_unavailable", "engine unavailable: worker stopped", cors, None)?;
        return Ok(RequestOutcome::error(503, "engine_unavailable", None));
    }
    http::respond_with_cors(stream, 200, "text/plain", b"ok", cors)?;
    Ok(RequestOutcome::ok(200, None))
}

pub(super) fn respond_ready(app: &App, stream: &mut TcpStream, cors: Option<&str>) -> std::io::Result<RequestOutcome> {
    match app.engine.readiness() {
        Readiness::Ready => {
            http::respond_with_cors(stream, 200, "text/plain", b"ready", cors)?;
            Ok(RequestOutcome::ok(200, None))
        }
        Readiness::QueueFull => {
            http::respond_error_typed(stream, 503, "server_is_overloaded", "server busy: request queue is full", cors, Some(OVERLOAD_RETRY_AFTER_SECS))?;
            Ok(RequestOutcome::error(503, "server_is_overloaded", None))
        }
        Readiness::Draining => {
            http::respond_error_typed(stream, 503, "engine_unavailable", "engine draining", cors, None)?;
            Ok(RequestOutcome::error(503, "engine_unavailable", None))
        }
        Readiness::Stopped => {
            http::respond_error_typed(stream, 503, "engine_unavailable", "engine unavailable: worker stopped", cors, None)?;
            Ok(RequestOutcome::error(503, "engine_unavailable", None))
        }
    }
}

pub(super) fn respond_metrics(app: &App, stream: &mut TcpStream, cors: Option<&str>) -> std::io::Result<RequestOutcome> {
    let body = app.metrics.render(app.engine.running_requests(), app.engine.waiting_requests());
    http::respond_with_cors(stream, 200, obs::PROMETHEUS_CONTENT_TYPE, body.as_bytes(), cors)?;
    Ok(RequestOutcome::ok(200, None))
}

fn peek_nonblocking(stream: &TcpStream) -> std::io::Result<bool> {
    stream.set_nonblocking(true)?;
    let res = stream.peek(&mut [0]);
    stream.set_nonblocking(false)?;
    match res {
        Ok(n) => Ok(n != 0),
        Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted) => Ok(false),
        Err(e) => Err(e),
    }
}

fn close_with_unread_body(stream: &mut TcpStream) {
    let _ = stream.shutdown(std::net::Shutdown::Write);
    if stream.set_nonblocking(true).is_ok() {
        let mut drain = [0u8; 4096];
        let _ = std::io::Read::read(stream, &mut drain);
    }
}

fn reject_request(app: &App, stream: &mut TcpStream, status: u16, code: &'static str, msg: &str, retry_after: Option<u32>, started: Instant) -> std::io::Result<()> {
    let request_id = app.mint_request_id();
    let (res, _) = http::with_response_options(false, false, Some(request_id.clone()), || http::respond_error_typed(stream, status, code, msg, None, retry_after));
    app.metrics.record_http_request(obs::Route::Unknown, status);
    app.logger.log(obs::HttpLogEntry::new("-", "-", status, started.elapsed(), Some(code), Some(request_id), None));
    close_with_unread_body(stream);
    res
}

pub(super) fn wait_for_request(stream: &TcpStream, app: &App, idle: Duration) -> std::io::Result<bool> {
    let until = Instant::now() + idle;
    loop {
        let remaining = until.saturating_duration_since(Instant::now());
        if app.engine.draining() {
            return peek_nonblocking(stream);
        }
        if remaining.is_zero() {
            return Ok(false);
        }
        stream.set_read_timeout(Some(remaining.min(Duration::from_millis(200))))?;
        match stream.peek(&mut [0]) {
            Ok(n) => return Ok(n != 0),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted) => {}
            Err(e) => return Err(e),
        }
    }
}

pub(super) fn handle_connection(app: &App, mut stream: TcpStream, lane: Lane, mut reads: Option<limits::Counted<std::net::IpAddr>>) -> std::io::Result<()> {
    let Lane { mut head, reading, bodies, head_time, body_time, idle_time, max_requests, fast } = lane;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(if fast.is_some() { FAST_WRITE_TIME } else { WRITE_TIME }));
    let mut pending_buf = Vec::new();
    let mut served = 0usize;
    loop {
        if served > 0 {
            // Idle sockets hold only their connection slot. Start the next request's clock and
            // acquire read quotas once its first byte is available, including pipelined data.
            if pending_buf.is_empty() && !wait_for_request(&stream, app, idle_time)? {
                return Ok(());
            }
        }
        let started = Instant::now();
        if served > 0 {
            if app.engine.draining() {
                return reject_request(app, &mut stream, 503, "engine_unavailable", "engine draining", None, started);
            }
            if let Some((counter, limit)) = &reading {
                head = Slot::try_acquire(counter, *limit);
                if head.is_none() {
                    return reject_request(app, &mut stream, 503, "server_is_overloaded", "server busy: too many connections", Some(OVERLOAD_RETRY_AFTER_SECS), started);
                }
            }
            if let Ok(addr) = stream.peer_addr() {
                reads = app.limits.client_reads.take(addr.ip());
                if reads.is_none() {
                    drop(head.take());
                    return reject_request(app, &mut stream, 503, "server_is_overloaded", "server busy: too many connections", Some(OVERLOAD_RETRY_AFTER_SECS), started);
                }
            }
        }
        let read_head = http::read_head_buffered(&stream, &mut pending_buf, head_time, app.limits.max_body);
        // The head is in (or failed): release its slot immediately for the next connection.
        drop(head.take());
        let (mut req, body_reader) = match read_head {
            Ok(Some(pair)) => pair,
            Ok(None) => {
                drop(reads.take());
                return Ok(());
            }
            Err(http::ReadError::Refused(status, msg)) => {
                drop(reads.take());
                let code = http::error_code_for_status(status);
                let retry_after = (status == 503).then_some(OVERLOAD_RETRY_AFTER_SECS);
                return reject_request(app, &mut stream, status, code, msg, retry_after, started);
            }
            Err(http::ReadError::Io(e)) if served > 0 && matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock) => {
                drop(reads.take());
                return Ok(());
            }
            Err(http::ReadError::Io(e)) => {
                drop(reads.take());
                return Err(e);
            }
        };
        served += 1;
        let request_id = req.request_id.take().unwrap_or_else(|| app.mint_request_id());
        let (outcome, keep_open, body_unread) = match validate_head(app, &stream, &req, fast.is_some()) {
            PreBodyOutcome::Respond(action) => {
                let body_unread = body_reader.has_body();
                if body_unread {
                    body_reader.discard();
                } else {
                    body_reader.finish_no_body(&mut pending_buf)?;
                }
                drop(reads.take());
                let allow_keep_alive = !body_unread && req.keep_alive && served < max_requests && !app.engine.draining();
                let (outcome, keep_open) = http::with_response_options(req.method == "HEAD", allow_keep_alive, Some(request_id.clone()), || respond_pre_body(app, &mut stream, &req, action));
                (outcome?, keep_open, body_unread)
            }
            PreBodyOutcome::ReadBody { spec, turn } => {
                // Hold the client's concurrency guard across body reading and request execution.
                let _turn = turn;
                let admit = |len: Option<usize>| {
                    let busy = |msg| Err(http::ReadError::Refused(503, msg));
                    let initial = match len {
                        Some(0) => return Ok((None, None)),
                        Some(n) => n,
                        None => 0,
                    };
                    let slot = match &bodies {
                        Some((counter, limit)) => match Slot::try_acquire(counter, *limit) {
                            Some(s) => Some(s),
                            None => return busy("server busy: too many requests are being sent"),
                        },
                        None => None,
                    };
                    match app.limits.bodies.take(initial) {
                        Some(room) => Ok((slot, Some(room))),
                        None => busy("server busy: too many request bytes are being processed"),
                    }
                };
                let grow = |(_slot, room): &mut (Option<Slot>, Option<limits::Taken>), more: usize| {
                    if let Some(r) = room
                        && !r.take_more(more)
                    {
                        return Err(http::ReadError::Refused(503, "server busy: too many request bytes are being processed"));
                    }
                    Ok(())
                };
                let body_read = body_reader.read_body(&mut pending_buf, body_time, app.limits.max_body, admit, grow);
                drop(reads.take());
                match body_read {
                    Ok((raw, (_slot, room))) => {
                        let allow_keep_alive = req.keep_alive && served < max_requests && !app.engine.draining();
                        let (outcome, keep_open) =
                            http::with_response_options(req.method == "HEAD", allow_keep_alive, Some(request_id.clone()), || dispatch_body_route(app, &mut stream, &req, spec, (raw, room), started));
                        (outcome?, keep_open, false)
                    }
                    Err(http::ReadError::Refused(status, msg)) => {
                        let cors = app.cors_origin(&req);
                        let code = http::error_code_for_status(status);
                        let retry_after = (status == 503).then_some(OVERLOAD_RETRY_AFTER_SECS);
                        let (res, _) =
                            http::with_response_options(req.method == "HEAD", false, Some(request_id.clone()), || http::respond_error_typed(&mut stream, status, code, msg, cors, retry_after));
                        res?;
                        (RequestOutcome::error(status, code, None), false, true)
                    }
                    Err(http::ReadError::Io(e)) => return Err(e),
                }
            }
        };
        let route = obs::Route::from_path(&req.path);
        app.metrics.record_http_request(route, outcome.status);
        if let Some(stream_outcome) = outcome.stream_outcome {
            app.metrics.record_stream_outcome(route, stream_outcome);
        }
        app.logger.log(obs::HttpLogEntry::new(&req.method, &req.path, outcome.status, started.elapsed(), outcome.error_code, Some(request_id), outcome.generation_id));
        if body_unread {
            close_with_unread_body(&mut stream);
        }
        if !keep_open || app.engine.draining() {
            return Ok(());
        }
    }
}

enum PreBodyOutcome<'a> {
    Respond(PreBodyAction<'a>),
    ReadBody { spec: &'static routes::RouteSpec, turn: limits::Counted<u64> },
}

enum PreBodyAction<'a> {
    FastOverload,
    HostForbidden,
    Options,
    MethodNotAllowed(&'static [&'static str]),
    NotFound,
    MatchedNoBody(&'static routes::RouteSpec, Option<&'a str>),
    UnsupportedEncoding,
    UnsupportedContentType,
    TooManyRequests,
    EngineStopped,
    EngineDraining,
}

fn validate_head<'a>(app: &App, stream: &TcpStream, req: &'a http::Request, fast_only: bool) -> PreBodyOutcome<'a> {
    use routes::{Gate, Resolution, RouteId};
    let resolved = routes::resolve(&req.method, &req.path, |gate| match gate {
        Gate::Always => true,
        Gate::DrainLoopback => app.engine.has_drain() && stream.peer_addr().is_ok_and(|a| a.ip().is_loopback()),
        Gate::Responses => app.responses.is_some(),
        Gate::CodexCatalog => app.responses.as_ref().is_some_and(|r| r.catalog.is_some()),
    });
    if fast_only && !matches!(resolved, Resolution::Matched { spec, .. } if spec.fast_probe) {
        return PreBodyOutcome::Respond(PreBodyAction::FastOverload);
    }
    if !routes::is_fast_probe_path(&req.path) && !app.hosts.takes(req.host.as_deref()) {
        return PreBodyOutcome::Respond(PreBodyAction::HostForbidden);
    }
    if req.method == "OPTIONS" {
        return PreBodyOutcome::Respond(PreBodyAction::Options);
    }
    let (spec, param) = match resolved {
        Resolution::Matched { spec, param } => (spec, param),
        Resolution::MethodNotAllowed(allow) => return PreBodyOutcome::Respond(PreBodyAction::MethodNotAllowed(allow)),
        Resolution::NotFound => return PreBodyOutcome::Respond(PreBodyAction::NotFound),
    };
    match spec.id {
        RouteId::Health | RouteId::Ready | RouteId::Metrics | RouteId::Drained | RouteId::Models | RouteId::ModelById | RouteId::CodexModels => {
            PreBodyOutcome::Respond(PreBodyAction::MatchedNoBody(spec, param))
        }
        RouteId::Responses | RouteId::Completions | RouteId::ChatCompletions | RouteId::Tokenize => {
            if !is_supported_content_encoding(req.content_encoding.as_deref()) {
                return PreBodyOutcome::Respond(PreBodyAction::UnsupportedEncoding);
            }
            if !is_json_content_type(req.content_type.as_deref()) {
                return PreBodyOutcome::Respond(PreBodyAction::UnsupportedContentType);
            }
            let Some(turn) = client_turn(app, stream, req) else {
                return PreBodyOutcome::Respond(PreBodyAction::TooManyRequests);
            };
            if spec.id != RouteId::Tokenize && !app.engine.running() {
                return PreBodyOutcome::Respond(PreBodyAction::EngineStopped);
            }
            if app.engine.draining() {
                return PreBodyOutcome::Respond(PreBodyAction::EngineDraining);
            }
            PreBodyOutcome::ReadBody { spec, turn }
        }
    }
}

fn respond_pre_body(app: &App, stream: &mut TcpStream, req: &http::Request, action: PreBodyAction<'_>) -> std::io::Result<RequestOutcome> {
    use routes::RouteId;
    let cors = app.cors_origin(req);
    match action {
        PreBodyAction::FastOverload => {
            http::respond_error_typed(stream, 503, "server_is_overloaded", "server busy: too many connections", cors, Some(OVERLOAD_RETRY_AFTER_SECS))?;
            Ok(RequestOutcome::error(503, "server_is_overloaded", None))
        }
        PreBodyAction::HostForbidden => {
            http::respond_error(stream, 403, "this server does not go by the name in the Host header (allow it with --allowed-host or ASTRAL_ALLOWED_HOSTS)")?;
            Ok(RequestOutcome::error(403, http::error_code_for_status(403), None))
        }
        PreBodyAction::Options => match cors {
            Some(origin) => {
                http::respond_preflight(stream, origin, req.cors_request_headers.as_deref())?;
                Ok(RequestOutcome::ok(200, None))
            }
            None => {
                http::respond_error(stream, 403, "CORS origin not allowed")?;
                Ok(RequestOutcome::error(403, http::error_code_for_status(403), None))
            }
        },
        PreBodyAction::MethodNotAllowed(allow) => {
            http::respond_method_not_allowed(stream, allow, cors, req.method == "HEAD")?;
            Ok(RequestOutcome::error(405, "method_not_allowed", None))
        }
        PreBodyAction::NotFound => {
            http::respond_error_with_cors(stream, 404, "not found", cors)?;
            Ok(RequestOutcome::error(404, "not_found", None))
        }
        PreBodyAction::MatchedNoBody(spec, param) => match spec.id {
            RouteId::Health => respond_health(app, stream, cors),
            RouteId::Ready => respond_ready(app, stream, cors),
            RouteId::Metrics => respond_metrics(app, stream, cors),
            RouteId::Drained => match app.engine.drain_status(|| app.limits.client_requests.held()) {
                Some((status, state)) => {
                    http::respond_json(stream, status, &state)?;
                    Ok(if status == 200 { RequestOutcome::ok(status, None) } else { RequestOutcome::error(status, "engine_unavailable", None) })
                }
                None => {
                    http::respond_error(stream, 404, "not found")?;
                    Ok(RequestOutcome::error(404, "not_found", None))
                }
            },
            RouteId::Models => {
                http::respond_json_with_cors(stream, 200, &json!({ "object": "list", "data": [model_object(app)] }), cors)?;
                Ok(RequestOutcome::ok(200, None))
            }
            RouteId::ModelById => {
                let err = match routes::percent_decode(param.unwrap_or_default()) {
                    Ok(id) if id == app.model => {
                        http::respond_json_with_cors(stream, 200, &model_object(app), cors)?;
                        return Ok(RequestOutcome::ok(200, None));
                    }
                    Ok(id) => ApiErr::new(404, "model_not_found", Some("model"), format!("model {id:?} is not served here (this server serves {:?})", app.model)),
                    Err(msg) => ApiErr::bad("model", msg),
                };
                err.respond(stream, cors)?;
                Ok(RequestOutcome::from_api_err(&err, None))
            }
            RouteId::CodexModels => {
                http::respond_with_cors(stream, 200, "application/json", app.responses.as_ref().and_then(|r| r.catalog.as_deref()).unwrap_or_default(), cors)?;
                Ok(RequestOutcome::ok(200, None))
            }
            RouteId::Responses | RouteId::Completions | RouteId::ChatCompletions | RouteId::Tokenize => unreachable!(),
        },
        PreBodyAction::UnsupportedEncoding => {
            http::respond_error_with_cors(stream, 415, "unsupported Content-Encoding: only uncompressed identity request bodies are supported", cors)?;
            Ok(RequestOutcome::error(415, http::error_code_for_status(415), None))
        }
        PreBodyAction::UnsupportedContentType => {
            http::respond_error_with_cors(stream, 415, "Content-Type must be application/json", cors)?;
            Ok(RequestOutcome::error(415, http::error_code_for_status(415), None))
        }
        PreBodyAction::TooManyRequests => too_many(stream, cors),
        PreBodyAction::EngineStopped => {
            http::respond_error_typed(stream, 503, "engine_unavailable", "engine unavailable: worker stopped", cors, None)?;
            Ok(RequestOutcome::error(503, "engine_unavailable", None))
        }
        PreBodyAction::EngineDraining => {
            http::respond_error_typed(stream, 503, "engine_unavailable", "engine draining", cors, None)?;
            Ok(RequestOutcome::error(503, "engine_unavailable", None))
        }
    }
}

fn dispatch_body_route(
    app: &App,
    stream: &mut TcpStream,
    req: &http::Request,
    spec: &'static routes::RouteSpec,
    raw_body: (Vec<u8>, Option<limits::Taken>),
    started: Instant,
) -> std::io::Result<RequestOutcome> {
    use routes::RouteId;
    let (raw, room) = raw_body;
    let cors = app.cors_origin(req);
    let body = match parse(raw) {
        Ok(json) => Body { json, _room: room },
        Err(e) => {
            http::respond_error_with_cors(stream, 400, &format!("invalid JSON: {e}"), cors)?;
            return Ok(RequestOutcome::error(400, "invalid_request", None));
        }
    };
    let caller = Caller::of(stream, req);
    match spec.id {
        RouteId::Responses => responses::handle(app, stream, body, caller, cors, started),
        RouteId::Tokenize => tokenize(app, stream, body, cors),
        RouteId::Completions | RouteId::ChatCompletions => generate(app, stream, body, spec.id == RouteId::ChatCompletions, caller, cors, started),
        _ => unreachable!(),
    }
}
