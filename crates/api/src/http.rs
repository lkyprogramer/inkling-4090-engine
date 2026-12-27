// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! A minimal HTTP/1.1 layer on `std::net`: one request per connection (`Connection: close`),
//! `Content-Length` bodies, plain responses and Server-Sent Events.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

pub struct Request {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
    pub origin: Option<String>,
    pub host: Option<String>,
    pub content_type: Option<String>,
    /// Q4-25: the scheduling headers kept (at most 64 characters each): `x-astral-priority` and Codex's `x-openai-subagent`.
    pub priority: Option<String>,
    pub subagent: Option<String>,
    /// A hash of the `Authorization` header, to tell clients apart; the header itself is not kept.
    pub client: Option<u64>,
    /// Optional client-supplied `x-request-id` header (sanitized and capped at 64 chars).
    pub request_id: Option<String>,
}

/// Limits of a request's head: the bytes of one line, the header lines and the bytes of all lines.
const MAX_LINE: usize = 16 << 10;
const MAX_HEADERS: usize = 128;
const MAX_HEAD: usize = 64 << 10;

/// The longest a client may take to send its request line and headers.
pub(crate) const HEAD_READ_TIME: Duration = Duration::from_secs(5);
/// The longest a client may take to send its request body once the headers are in.
pub(crate) const READ_TIME: Duration = Duration::from_secs(120);
/// A body must come in at this rate (bytes a second) on average once BODY_GRACE is over.
const BODY_RATE: f64 = 16384.0;
const BODY_GRACE: Duration = Duration::from_secs(5);

/// Why no request was read.
#[derive(Debug)]
pub enum ReadError {
    /// The connection failed or timed out: nothing to answer.
    Io(io::Error),
    /// Answered with this status and message.
    Refused(u16, &'static str),
}

impl From<io::Error> for ReadError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Reads from the stream until a deadline, however slowly the bytes come.
struct Timed<'a> {
    stream: &'a TcpStream,
    until: Instant,
}

impl Read for Timed<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left))?;
        self.stream.read(buf)
    }
}

/// One line of a request's head without its line break, its bytes taken off `room`; None at the end of the stream.
fn head_line(r: &mut impl BufRead, room: &mut usize) -> Result<Option<String>, ReadError> {
    let cap = MAX_LINE.min(*room);
    let mut line = Vec::new();
    let n = Read::take(&mut *r, cap as u64 + 1).read_until(b'\n', &mut line)?;
    if n == 0 {
        return Ok(None);
    }
    if n > cap {
        return Err(ReadError::Refused(431, "the request head is too large"));
    }
    if line.pop() != Some(b'\n') {
        return Err(ReadError::Refused(400, "the request head is cut off"));
    }
    *room -= n;
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    String::from_utf8(line).map(Some).map_err(|_| ReadError::Refused(400, "the request head is not UTF-8"))
}

/// Reads one request. `Ok(None)` when the client closed the connection before sending one.
pub fn read_request(stream: &TcpStream) -> Result<Option<Request>, ReadError> {
    read_request_with_timeouts(stream, HEAD_READ_TIME, READ_TIME)
}

/// Reads one request with separate deadlines for the request head (request line and headers)
/// and for the body once valid headers finish.
pub(crate) fn read_request_with_timeouts(stream: &TcpStream, head_time: Duration, body_time: Duration) -> Result<Option<Request>, ReadError> {
    let whole = read_request_admitted(stream, head_time, body_time, crate::limits::MAX_BODY, |_| Ok(()))?;
    Ok(whole.map(|(req, ())| req))
}

/// [`read_request_with_timeouts`] with bodies of at most `max_body` bytes. Once the head is in, `admit` gets the body's length and
/// gives what the request holds from then on, or refuses it before any of the body is read.
pub(crate) fn read_request_admitted<G>(
    stream: &TcpStream,
    head_time: Duration,
    body_time: Duration,
    max_body: usize,
    admit: impl FnOnce(usize) -> Result<G, ReadError>,
) -> Result<Option<(Request, G)>, ReadError> {
    let refused = |status, msg| Err(ReadError::Refused(status, msg));
    let mut r = BufReader::new(Timed { stream, until: Instant::now() + head_time });
    let mut room = MAX_HEAD;
    let Some(line) = head_line(&mut r, &mut room)? else { return Ok(None) };
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else { return refused(400, "bad request line") };
    let path = target.split('?').next().unwrap_or("").to_string();
    let mut len: Option<usize> = None;
    let (mut origin, mut content_type, mut host) = (None, None, None);
    let (mut priority, mut subagent, mut client, mut request_id) = (None, None, None, None);
    let keep = |v: &str| v.chars().take(64).collect::<String>();
    let mut headers = 0;
    loop {
        let Some(h) = head_line(&mut r, &mut room)? else { return refused(400, "the request head is cut off") };
        if h.is_empty() {
            break;
        }
        headers += 1;
        if headers > MAX_HEADERS {
            return refused(431, "too many request headers");
        }
        let Some((k, v)) = h.split_once(':') else { return refused(400, "a header line without a colon") };
        // RFC 9112 5.1: no whitespace around a field name (a folded line starts with some).
        if k.is_empty() || k.contains(|c: char| c.is_ascii_whitespace()) {
            return refused(400, "bad header name");
        }
        let v = v.trim();
        if k.eq_ignore_ascii_case("content-length") {
            let n = if v.bytes().all(|b| b.is_ascii_digit()) { v.parse().ok() } else { None };
            let Some(n) = n else { return refused(400, "bad content-length") };
            if len.is_some_and(|l| l != n) {
                return refused(400, "two different content-length headers");
            }
            len = Some(n);
        } else if k.eq_ignore_ascii_case("transfer-encoding") {
            return refused(501, "transfer-encoding is not supported: send the body with a content-length");
        } else if k.eq_ignore_ascii_case("origin") {
            origin = Some(v.to_string());
        } else if k.eq_ignore_ascii_case("host") {
            if host.replace(v.to_string()).is_some() {
                return refused(400, "two host headers");
            }
        } else if k.eq_ignore_ascii_case("content-type") {
            content_type = Some(v.to_string());
        } else if k.eq_ignore_ascii_case("x-astral-priority") {
            priority = Some(keep(v));
        } else if k.eq_ignore_ascii_case("x-openai-subagent") {
            subagent = Some(keep(v));
        } else if k.eq_ignore_ascii_case("authorization") {
            client = Some(client_key(v));
        } else if k.eq_ignore_ascii_case("x-request-id") {
            let cleaned: String = v.chars().filter(|c| !c.is_control()).take(64).collect();
            if !cleaned.is_empty() {
                request_id = Some(cleaned);
            }
        }
    }
    let len = len.unwrap_or(0);
    if len > max_body {
        return refused(413, "request body too large");
    }
    let held = admit(len)?;
    // Valid headers finished: from the short head deadline to the body's, which a body slower than BODY_RATE meets early.
    let start = Instant::now();
    // The buffer grows with what arrives, not with what the header claims.
    let mut body = Vec::with_capacity(len.min(1 << 20));
    while body.len() < len {
        r.get_mut().until = start + body_time.min(slowest(body.len()));
        let n = match r.fill_buf() {
            Ok([]) => return refused(400, "the request body is cut off"),
            Ok(b) => {
                let n = b.len().min(len - body.len());
                body.extend_from_slice(&b[..n]);
                n
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        };
        r.consume(n);
    }
    stream.set_read_timeout(None)?;
    Ok(Some((Request { method: method.to_string(), path, body, origin, host, content_type, priority, subagent, client, request_id }, held)))
}

/// The longest the first `got` bytes of a body may have taken when the next ones come.
fn slowest(got: usize) -> Duration {
    BODY_GRACE + Duration::from_secs_f64(got as f64 / BODY_RATE)
}

/// A number that stands for this client in this process.
pub(crate) fn client_key(v: impl std::hash::Hash) -> u64 {
    static KEYS: std::sync::OnceLock<std::hash::RandomState> = std::sync::OnceLock::new();
    std::hash::BuildHasher::hash_one(KEYS.get_or_init(Default::default), v)
}

/// The server owns blocking streams. A blocking write can make steady partial progress
/// inside a single syscall for longer than SO_SNDTIMEO, so never begin one on a deadline.
fn send(stream: &mut TcpStream, bytes: &[u8]) -> io::Result<()> {
    send_parts(stream, &[bytes])
}

fn send_parts(stream: &mut TcpStream, parts: &[&[u8]]) -> io::Result<()> {
    let Some(limit) = stream.write_timeout()? else {
        return parts.iter().try_for_each(|part| stream.write_all(part));
    };
    let start = Instant::now();
    stream.set_nonblocking(true)?;
    let result = write_parts(stream, parts, start, limit, || {});
    stream.set_nonblocking(false)?;
    result
}

fn write_parts(stream: &mut TcpStream, parts: &[&[u8]], start: Instant, limit: Duration, mut stalled: impl FnMut()) -> io::Result<()> {
    parts.iter().try_for_each(|part| {
        let mut rest = *part;
        while !rest.is_empty() {
            let left = limit.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            match stream.write(rest) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => {
                    rest = &rest[n..];
                    if !rest.is_empty() {
                        stalled();
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                // Only back off when the socket actually filled, never between SSE frames.
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    stalled();
                    std::thread::sleep(left.min(Duration::from_millis(1)));
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    })
}

/// Own the socket mode for the whole SSE reply. Polling and writes share the same
/// nonblocking socket, so a small frame takes one write and no socket option changes.
pub(crate) struct EventStream<'a> {
    pub(crate) raw: &'a mut TcpStream,
    streaming: bool,
    timeout: Duration,
    pub(crate) clock: crate::OutputClock,
    pub(crate) halt: &'a std::sync::atomic::AtomicBool,
}

impl<'a> EventStream<'a> {
    pub(crate) fn new(raw: &'a mut TcpStream, streaming: bool, limit: Option<Duration>, halt: &'a std::sync::atomic::AtomicBool) -> io::Result<Self> {
        let timeout = raw.write_timeout()?.unwrap_or(crate::WRITE_TIME);
        if streaming {
            raw.set_nonblocking(true)?;
        }
        Ok(Self { raw, streaming, timeout, clock: crate::OutputClock { first: None, limit }, halt })
    }

    fn write(&mut self, data: &[u8]) -> io::Result<()> {
        debug_assert!(self.streaming);
        write_event(self.raw, data, self.timeout, &self.clock, self.halt)
    }

    pub(crate) fn data(&mut self, data: &str) -> io::Result<()> {
        self.write(format!("data: {data}\n\n").as_bytes())
    }

    pub(crate) fn event(&mut self, event: &str, data: &str) -> io::Result<()> {
        self.write(format!("event: {event}\ndata: {data}\n\n").as_bytes())
    }

    pub(crate) fn keepalive(&mut self) -> io::Result<()> {
        self.write(b": keepalive\n\n")
    }

    pub(crate) fn disconnected(&mut self, pending: &mut PendingResponse) -> bool {
        if !self.streaming {
            return pending.client_disconnected(self.raw);
        }
        pending.check(self.raw, true, |stream, probe| write_event(stream, probe, self.timeout, &self.clock, self.halt))
    }
}

fn write_event(stream: &mut TcpStream, bytes: &[u8], timeout: Duration, clock: &crate::OutputClock, halt: &std::sync::atomic::AtomicBool) -> io::Result<()> {
    // A stalled client must not extend GPU generation. Keep the separate socket
    // deadline so a recovering reader can still receive the finish event.
    write_parts(stream, &[bytes], Instant::now(), timeout, || {
        if clock.expired() {
            halt.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    })
}

impl Drop for EventStream<'_> {
    fn drop(&mut self) {
        if self.streaming {
            let _ = self.raw.set_nonblocking(false);
        }
    }
}

const STATUS_PREFIX: &str = "HTTP/1.1 ";

/// Tracks the reply while generation is pending, including any bytes sent to probe a read EOF.
pub(crate) struct PendingResponse {
    streaming: bool,
    saw_eof: bool,
    /// Bytes the client sent after its request (read and dropped).
    extra: usize,
    cors_origin: Option<String>,
}

/// Most bytes a client may send after its request before it counts as broken.
const MAX_EXTRA: usize = 4096;

impl PendingResponse {
    pub(crate) fn new(streaming: bool, cors_origin: Option<&str>) -> Self {
        Self { streaming, saw_eof: false, extra: 0, cors_origin: cors_origin.map(str::to_string) }
    }

    fn client_disconnected(&mut self, stream: &mut TcpStream) -> bool {
        self.check(stream, false, send)
    }

    fn check(&mut self, stream: &mut TcpStream, nonblocking: bool, probe_write: impl FnOnce(&mut TcpStream, &[u8]) -> io::Result<()>) -> bool {
        if !matches!(stream.take_error(), Ok(None)) {
            return true;
        }
        if self.saw_eof {
            return false;
        }
        if !nonblocking && stream.set_nonblocking(true).is_err() {
            return true;
        }
        // Bytes after the request are dropped: left unread, they would hide the end of the stream.
        let mut buf = [0; 1024];
        let result = loop {
            match stream.read(&mut buf) {
                Ok(n) if n > 0 && self.extra <= MAX_EXTRA => self.extra += n,
                r => break r,
            }
        };
        if !nonblocking && stream.set_nonblocking(false).is_err() {
            return true;
        }
        match result {
            Ok(0) => {
                // A FIN also arrives when the client shuts down its write half. Sending valid
                // response bytes lets TCP report a reset if the peer has abandoned the socket.
                self.saw_eof = true;
                let probe = if self.streaming { b":\n\n".as_slice() } else { STATUS_PREFIX.as_bytes() };
                probe_write(stream, probe).is_err()
            }
            Ok(_) => true,
            Err(e) => !matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted),
        }
    }

    pub(crate) fn respond_json(&self, stream: &mut TcpStream, status: u16, value: &serde_json::Value) -> io::Result<()> {
        let extra = cors_headers(self.cors_origin.as_deref());
        write_response(stream, status, "application/json", value.to_string().as_bytes(), self.saw_eof && !self.streaming, &extra)
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "",
    }
}

fn cors_headers(cors_origin: Option<&str>) -> String {
    match cors_origin {
        Some(origin) => format!("Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\n"),
        None => String::new(),
    }
}

fn extra_headers(cors_origin: Option<&str>, retry_after: Option<u32>) -> String {
    let mut extra = cors_headers(cors_origin);
    if let Some(secs) = retry_after {
        use std::fmt::Write;
        let _ = write!(extra, "Retry-After: {secs}\r\n");
    }
    extra
}

pub fn respond(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) -> io::Result<()> {
    write_response(stream, status, content_type, body, false, "")
}

pub(crate) fn respond_with_cors(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8], cors_origin: Option<&str>) -> io::Result<()> {
    let extra = cors_headers(cors_origin);
    write_response(stream, status, content_type, body, false, &extra)
}

pub(crate) fn respond_preflight(stream: &mut TcpStream, cors_origin: &str) -> io::Result<()> {
    let extra = format!(
        "Access-Control-Allow-Origin: {cors_origin}\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-astral-priority, x-openai-subagent\r\n"
    );
    write_response(stream, 200, "text/plain", b"", false, &extra)
}

fn write_response(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8], prefix_sent: bool, extra_headers: &str) -> io::Result<()> {
    let prefix = if prefix_sent { "" } else { STATUS_PREFIX };
    let head = format!("{prefix}{status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n{extra_headers}\r\n", reason(status), body.len());
    send_parts(stream, &[head.as_bytes(), body])
}

pub fn respond_json(stream: &mut TcpStream, status: u16, v: &serde_json::Value) -> io::Result<()> {
    respond(stream, status, "application/json", v.to_string().as_bytes())
}

pub(crate) fn respond_json_with_cors(stream: &mut TcpStream, status: u16, v: &serde_json::Value, cors_origin: Option<&str>) -> io::Result<()> {
    respond_json_with_headers(stream, status, v, cors_origin, None)
}

pub(crate) fn respond_json_with_headers(stream: &mut TcpStream, status: u16, v: &serde_json::Value, cors_origin: Option<&str>, retry_after: Option<u32>) -> io::Result<()> {
    let extra = extra_headers(cors_origin, retry_after);
    write_response(stream, status, "application/json", v.to_string().as_bytes(), false, &extra)
}

/// SSE keepalive interval for long prefills and queued waits.
pub const SSE_KEEPALIVE: Duration = Duration::from_secs(15);

/// Default OpenAI-style error code for an HTTP status.
pub(crate) fn error_code_for_status(status: u16) -> &'static str {
    match status {
        400 => "invalid_request",
        404 => "not_found",
        405 => "method_not_allowed",
        413 => "request_too_large",
        431 => "request_header_fields_too_large",
        501 => "not_implemented",
        503 => "server_is_overloaded",
        _ if status >= 500 => "server_error",
        _ => "invalid_request",
    }
}

/// OpenAI-style error body with an explicit error code.
fn error_body_with_code(status: u16, code: &str, msg: &str) -> serde_json::Value {
    let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
    serde_json::json!({ "error": { "message": msg, "type": kind, "param": serde_json::Value::Null, "code": code } })
}

/// OpenAI-style error body.
fn error_body(status: u16, msg: &str) -> serde_json::Value {
    error_body_with_code(status, error_code_for_status(status), msg)
}

pub fn respond_error(stream: &mut TcpStream, status: u16, msg: &str) -> io::Result<()> {
    respond_json(stream, status, &error_body(status, msg))
}

pub(crate) fn respond_error_with_cors(stream: &mut TcpStream, status: u16, msg: &str, cors_origin: Option<&str>) -> io::Result<()> {
    respond_json_with_cors(stream, status, &error_body(status, msg), cors_origin)
}

pub(crate) fn respond_error_typed(stream: &mut TcpStream, status: u16, code: &str, msg: &str, cors_origin: Option<&str>, retry_after: Option<u32>) -> io::Result<()> {
    respond_json_with_headers(stream, status, &error_body_with_code(status, code, msg), cors_origin, retry_after)
}

/// Best-effort non-blocking 503 overload response with `Retry-After`, safe to call on the accepting thread.
pub(crate) fn write_busy_nonblocking(stream: &mut TcpStream, retry_after: u32, msg: &str) {
    let body = error_body_with_code(503, "server_is_overloaded", msg).to_string();
    let wire = format!("HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nRetry-After: {retry_after}\r\n\r\n{body}", body.len());
    if stream.set_nonblocking(true).is_err() {
        return;
    }
    let mut rest = wire.as_bytes();
    while !rest.is_empty() {
        match stream.write(rest) {
            Ok(0) => break,
            Ok(n) => rest = &rest[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let mut drain = [0u8; 4096];
    let _ = stream.read(&mut drain);
}

pub fn sse_start(stream: &mut TcpStream) -> io::Result<()> {
    sse_start_with_cors(stream, None)
}

pub(crate) fn sse_start_with_cors(stream: &mut TcpStream, cors_origin: Option<&str>) -> io::Result<()> {
    let extra = cors_headers(cors_origin);
    let head = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{extra}\r\n");
    send(stream, head.as_bytes())
}

/// A named Server-Sent Event: an `event:` line, then the data (one JSON line), in one write.
pub fn sse_event(stream: &mut TcpStream, event: &str, data: &str) -> io::Result<()> {
    send(stream, format!("event: {event}\ndata: {data}\n\n").as_bytes())
}

pub fn sse_send(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    send(stream, format!("data: {data}\n\n").as_bytes())
}

/// An SSE comment frame (`: <comment>\n\n`), used as a keepalive on `/v1/completions`.
pub fn sse_comment(stream: &mut TcpStream, comment: &str) -> io::Result<()> {
    send(stream, format!(": {comment}\n\n").as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// What a request of these bytes (then the end of the stream) reads as.
    fn read(bytes: &[u8]) -> Result<Option<Request>, ReadError> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let bytes = bytes.to_vec();
        let sender = std::thread::spawn(move || {
            // The server may refuse (and close) before the end.
            let _ = client.write_all(&bytes);
            let _ = client.shutdown(std::net::Shutdown::Write);
            client
        });
        let r = read_request(&server);
        drop(server);
        sender.join().unwrap();
        r
    }

    fn status(bytes: &[u8]) -> Option<u16> {
        match read(bytes) {
            Err(ReadError::Refused(s, _)) => Some(s),
            _ => None,
        }
    }

    #[test]
    fn a_request_is_read_whole() {
        let r = read(
            b"POST /v1/x?y=1 HTTP/1.1\r\nHost: a\r\nOrigin: https://app.example\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: 5\r\ncontent-length: 5\r\nX-Astral-Priority:  background \r\nEmpty:\r\n\r\nhelloMORE",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (r.method.as_str(), r.path.as_str(), r.body.as_slice(), r.origin.as_deref(), r.content_type.as_deref(), r.priority.as_deref()),
            ("POST", "/v1/x", b"hello".as_slice(), Some("https://app.example"), Some("application/json; charset=utf-8"), Some("background"))
        );
        // Bare line feeds, no body.
        let r = read(b"GET /health HTTP/1.1\nHost: a\n\n").unwrap().unwrap();
        assert_eq!((r.method.as_str(), r.body.len(), r.origin.as_deref(), r.content_type.as_deref()), ("GET", 0, None, None));
        assert!(read(b"").unwrap().is_none());
    }

    fn capture_response(write: impl FnOnce(&mut TcpStream) -> io::Result<()>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        write(&mut server).unwrap();
        drop(server);
        let mut out = String::new();
        client.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn responses_omit_wildcard_cors_and_emit_explicit_origin_when_provided() {
        let plain = capture_response(|s| respond(s, 200, "text/plain", b"ok"));
        assert!(plain.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(!plain.contains("Access-Control-Allow-Origin"), "{plain}");
        assert!(!plain.contains("Vary: Origin"), "{plain}");

        let err_415 = capture_response(|s| respond_error(s, 415, "unsupported media type"));
        assert!(err_415.starts_with("HTTP/1.1 415 Unsupported Media Type\r\n"), "{err_415}");
        assert!(!err_415.contains("Access-Control-Allow-Origin"), "{err_415}");

        let err_403 = capture_response(|s| respond_error(s, 403, "forbidden"));
        assert!(err_403.starts_with("HTTP/1.1 403 Forbidden\r\n"), "{err_403}");
        assert!(!err_403.contains("Access-Control-Allow-Origin"), "{err_403}");

        let sse_default = capture_response(sse_start);
        assert!(sse_default.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(!sse_default.contains("Access-Control-Allow-Origin"), "{sse_default}");
        assert!(!sse_default.contains("Vary: Origin"), "{sse_default}");

        let with_origin = capture_response(|s| respond_with_cors(s, 200, "text/plain", b"ok", Some("https://ui.example")));
        assert!(with_origin.contains("\r\nAccess-Control-Allow-Origin: https://ui.example\r\n"), "{with_origin}");
        assert!(with_origin.contains("\r\nVary: Origin\r\n"), "{with_origin}");

        let sse_origin = capture_response(|s| sse_start_with_cors(s, Some("https://ui.example")));
        assert!(sse_origin.contains("\r\nAccess-Control-Allow-Origin: https://ui.example\r\n"), "{sse_origin}");
        assert!(sse_origin.contains("\r\nVary: Origin\r\n"), "{sse_origin}");
    }

    #[test]
    fn malformed_requests_are_refused() {
        for (name, head, want) in [
            ("no target", "GET\r\n\r\n", 400),
            ("cut in the request line", "GET / HT", 400),
            ("cut in the head", "GET / HTTP/1.1\r\nHost: a\r\n", 400),
            ("no colon", "GET / HTTP/1.1\r\nHost\r\n\r\n", 400),
            ("space before the colon", "POST / HTTP/1.1\r\nContent-Length : 3\r\n\r\nabc", 400),
            ("folded line", "GET / HTTP/1.1\r\nA: b\r\n c: d\r\n\r\n", 400),
            ("signed length", "POST / HTTP/1.1\r\nContent-Length: +3\r\n\r\nabc", 400),
            ("empty length", "POST / HTTP/1.1\r\nContent-Length:\r\n\r\nabc", 400),
            ("two lengths", "POST / HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd", 400),
            ("short body", "POST / HTTP/1.1\r\nContent-Length: 4\r\n\r\nabc", 400),
            ("chunked", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 501),
            ("large body", "POST / HTTP/1.1\r\nContent-Length: 67108865\r\n\r\n", 413),
        ] {
            assert_eq!(status(head.as_bytes()), Some(want), "{name}");
        }
    }

    #[test]
    fn the_head_is_bounded() {
        let line = |n: usize| format!("GET / HTTP/1.1\r\nA: {}\r\n\r\n", "x".repeat(n));
        assert!(read(line(MAX_LINE - 5).as_bytes()).unwrap().is_some());
        assert_eq!(status(line(MAX_LINE - 4).as_bytes()), Some(431));
        assert_eq!(status(&vec![b'x'; MAX_LINE + 1]), Some(431));
        let lines = |n: usize, len: usize| format!("GET / HTTP/1.1\r\n{}\r\n", format!("A: {}\r\n", "x".repeat(len)).repeat(n));
        assert!(read(lines(MAX_HEADERS, 1).as_bytes()).unwrap().is_some());
        assert_eq!(status(lines(MAX_HEADERS + 1, 1).as_bytes()), Some(431));
        assert_eq!(status(lines(5, MAX_LINE - 100).as_bytes()), Some(431));
    }

    #[test]
    fn idle_socket_times_out_at_head_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let started = Instant::now();
        let err = read_request_with_timeouts(&server, Duration::from_millis(80), Duration::from_secs(5)).err().expect("idle socket must time out");
        let elapsed = started.elapsed();
        assert!(matches!(err, ReadError::Io(e) if matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock)));
        assert!(elapsed < Duration::from_secs(2), "timed out too late: {elapsed:?}");
    }

    #[test]
    fn partial_header_times_out_at_head_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        client.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n").unwrap();
        let started = Instant::now();
        let err = read_request_with_timeouts(&server, Duration::from_millis(80), Duration::from_secs(5)).err().expect("stalled headers must time out");
        let elapsed = started.elapsed();
        assert!(matches!(err, ReadError::Io(e) if matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock)));
        assert!(elapsed < Duration::from_secs(2), "timed out too late: {elapsed:?}");
    }

    #[test]
    fn slow_body_succeeds_within_body_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let sender = std::thread::spawn(move || {
            client.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\n").unwrap();
            std::thread::sleep(Duration::from_millis(120));
            client.write_all(b"hello").unwrap();
            client
        });
        let req = read_request_with_timeouts(&server, Duration::from_millis(60), Duration::from_secs(2)).unwrap().unwrap();
        assert_eq!((req.method.as_str(), req.path.as_str(), req.body.as_slice()), ("POST", "/v1/completions", b"hello".as_slice()));
        drop(server);
        sender.join().unwrap();
    }

    #[test]
    fn stalled_body_times_out_at_body_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        client.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n\r\nabc").unwrap();
        let started = Instant::now();
        let err = read_request_with_timeouts(&server, Duration::from_millis(60), Duration::from_millis(120)).err().expect("stalled body must time out");
        let elapsed = started.elapsed();
        assert!(matches!(err, ReadError::Io(e) if matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock)));
        assert!(elapsed < Duration::from_secs(2), "timed out too late: {elapsed:?}");
    }

    #[test]
    fn a_body_must_keep_a_rate() {
        assert_eq!((slowest(0), slowest(16384 * 10)), (BODY_GRACE, BODY_GRACE + Duration::from_secs(10)));
        assert!(slowest(8 << 20) > READ_TIME, "a body of the largest size may take the whole time");
    }

    #[test]
    fn bytes_after_the_request_do_not_hide_a_disconnect() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let connect = || {
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            (client, listener.accept().unwrap().0)
        };
        let gone = |server: &mut TcpStream, pending: &mut PendingResponse| {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !pending.client_disconnected(server) {
                if Instant::now() > deadline {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            true
        };
        let (mut client, mut server) = connect();
        let mut pending = PendingResponse::new(true, None);
        client.write_all(b"x").unwrap();
        std::thread::sleep(Duration::from_millis(20));
        assert!(!pending.client_disconnected(&mut server), "a byte too many alone is no disconnect");
        server.write_all(b"unread").unwrap();
        std::thread::sleep(Duration::from_millis(20));
        drop(client);
        assert!(gone(&mut server, &mut pending));

        // More than a little after the request: refused as broken.
        let (mut client, mut server) = connect();
        let mut pending = PendingResponse::new(true, None);
        client.write_all(&[b'x'; 3 * MAX_EXTRA]).unwrap();
        assert!(gone(&mut server, &mut pending));
    }

    fn still_blocking(server: &TcpStream) {
        server.set_read_timeout(Some(Duration::from_millis(20))).unwrap();
        let start = Instant::now();
        let e = server.peek(&mut [0u8; 1]).unwrap_err();
        assert!(matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock));
        assert!(start.elapsed() >= Duration::from_millis(10));
        server.set_read_timeout(None).unwrap();
    }

    #[test]
    fn timed_sse_and_stalled_writes_restore_the_socket() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        server.set_write_timeout(Some(Duration::from_millis(100))).unwrap();
        let timeout = server.write_timeout().unwrap();
        sse_send(&mut server, "ok").unwrap();
        let mut frame = [0; 10];
        client.read_exact(&mut frame).unwrap();
        assert_eq!(&frame, b"data: ok\n\n");
        still_blocking(&server);
        let body = vec![0; 32 << 20];
        let start = Instant::now();
        assert_eq!(send(&mut server, &body).unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(server.write_timeout().unwrap(), timeout);
        still_blocking(&server);
    }

    #[test]
    fn a_slow_reader_has_one_deadline_for_the_whole_answer() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        server.set_write_timeout(Some(Duration::from_millis(300))).unwrap();
        // Reads some all the time: no single write times out.
        let reader = std::thread::spawn(move || {
            let mut buf = vec![0; 256 << 10];
            while client.read(&mut buf).is_ok_and(|n| n > 0) {
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let start = Instant::now();
        let err = respond(&mut server, 200, "text/plain", &vec![b'x'; 256 << 20]).unwrap_err();
        assert!(matches!(err.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock), "{err}");
        assert!(start.elapsed() < Duration::from_secs(3), "{:?}", start.elapsed());
        assert_eq!(server.write_timeout().unwrap(), Some(Duration::from_millis(300)));
        drop(server);
        reader.join().unwrap();
    }

    #[test]
    fn backpressure_signals_the_output_limit_before_the_socket_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let mut server = listener.accept().unwrap().0;
        server.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
        let halt = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let mut live = EventStream::new(&mut server, true, Some(Duration::from_millis(40)), &halt).unwrap();
                live.clock.first = Some(Instant::now());
                live.write(&vec![b'x'; 32 << 20])
            });
            let until = Instant::now() + Duration::from_secs(1);
            while !halt.load(std::sync::atomic::Ordering::Relaxed) {
                assert!(Instant::now() < until, "generation continued while the socket was full");
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(!worker.is_finished());
            drop(_client);
            assert!(worker.join().unwrap().is_err());
        });
        assert_eq!(server.write_timeout().unwrap(), Some(Duration::from_secs(2)));
    }

    #[test]
    fn client_disconnected_uses_nonblocking_peek() {
        use std::net::Shutdown;

        let pair = || {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (server, _) = listener.accept().unwrap();
            (client, server)
        };

        // Healthy quiet client: 20 probes must return false without blocking on a read timeout.
        let (mut client, mut server) = pair();
        let mut pending = PendingResponse::new(true, None);
        let start = Instant::now();
        for _ in 0..20 {
            assert!(!pending.client_disconnected(&mut server));
        }
        let elapsed = start.elapsed();
        assert!(elapsed < Duration::from_millis(20), "20 non-blocking probes took {elapsed:?}");

        // The socket must be restored to blocking mode after probing.
        server.set_read_timeout(Some(Duration::from_millis(15))).unwrap();
        let block_start = Instant::now();
        let err = server.peek(&mut [0; 1]).unwrap_err();
        assert!(matches!(err.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut));
        assert!(block_start.elapsed() >= Duration::from_millis(10), "socket was left non-blocking");
        server.set_read_timeout(None).unwrap();

        // FIN need not be visible on the first poll, even on loopback.
        let wait_for_fin = |pending: &mut PendingResponse, server: &mut TcpStream| {
            let end = Instant::now() + Duration::from_secs(2);
            while !pending.saw_eof {
                assert!(!pending.client_disconnected(server));
                assert!(Instant::now() < end, "did not see half-close");
                if !pending.saw_eof {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        };
        // Half-close (streaming): probe writes `:\n\n`, returns false, and stays in blocking mode.
        client.shutdown(Shutdown::Write).unwrap();
        wait_for_fin(&mut pending, &mut server);
        let mut probe = [0u8; 3];
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        client.read_exact(&mut probe).unwrap();
        assert_eq!(&probe, b":\n\n");
        assert!(!pending.client_disconnected(&mut server));
        drop(client);

        // Half-close (non-streaming): probe writes `HTTP/1.1 ` and returns false.
        let (mut client, mut server) = pair();
        let mut pending = PendingResponse::new(false, None);
        client.shutdown(Shutdown::Write).unwrap();
        wait_for_fin(&mut pending, &mut server);
        let mut prefix = [0u8; STATUS_PREFIX.len()];
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        client.read_exact(&mut prefix).unwrap();
        assert_eq!(&prefix, STATUS_PREFIX.as_bytes());
        drop(client);

        // Client drop: disconnect is detected and returns true.
        let (client, mut server) = pair();
        let mut pending = PendingResponse::new(true, None);
        server.write_all(b"HTTP/1.1 200 OK\r\n\r\n").unwrap();
        assert_eq!(client.peek(&mut [0; 1]).unwrap(), 1);
        drop(client);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !pending.client_disconnected(&mut server) {
            assert!(Instant::now() < deadline, "did not detect dropped client");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
