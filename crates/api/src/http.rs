// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! A minimal HTTP/1.1 layer on `std::net`: `Content-Length` and `Transfer-Encoding: chunked` bodies,
//! `Expect: 100-continue`, bounded persistent connections (`Connection: keep-alive`), plain responses
//! and Server-Sent Events.

use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

pub struct Request {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
    pub origin: Option<String>,
    pub host: Option<String>,
    pub content_type: Option<String>,
    pub content_encoding: Option<String>,
    pub keep_alive: bool,
    /// Q4-25: the scheduling headers kept (at most 64 characters each): `x-astral-priority` and Codex's `x-openai-subagent`.
    pub priority: Option<String>,
    pub subagent: Option<String>,
    /// A hash of the `Authorization` header, to tell clients apart; the header itself is not kept.
    pub client: Option<u64>,
    /// Optional client-supplied `x-request-id` header (sanitized and capped at 64 chars).
    pub request_id: Option<String>,
    /// Optional client-supplied `Access-Control-Request-Headers` tokens (strict RFC 9110 tokens, bounded).
    pub cors_request_headers: Option<String>,
}

/// Limits of a request's head: the bytes of one line, the header lines and the bytes of all lines.
const MAX_LINE: usize = 16 << 10;
const MAX_HEADERS: usize = 128;
const MAX_HEAD: usize = 64 << 10;
const DEFAULT_CORS_ALLOW_HEADERS: &str = "Content-Type, Authorization, x-astral-priority, x-openai-subagent, x-request-id";
const CORS_PREFLIGHT_MAX_AGE_SECS: u32 = 600;
const MAX_CORS_REQUEST_HEADERS: usize = 64;
const MAX_CORS_REQUEST_HEADERS_LEN: usize = 4096;

/// RFC 9110 Section 5.6.2 `tchar` byte check.
fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_' | b'`' | b'|' | b'~')
}

/// Returns true when `s` is a non-empty RFC 9110 HTTP token (`1*tchar`).
fn is_http_token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(is_http_tchar)
}

/// Appends valid, deduplicated `Access-Control-Request-Headers` tokens within fixed count and byte bounds.
fn append_cors_request_headers(headers: &mut Vec<String>, total_len: &mut usize, raw: &str) {
    for token in raw.split(',').map(str::trim) {
        if headers.len() >= MAX_CORS_REQUEST_HEADERS {
            break;
        }
        if !is_http_token(token) || headers.iter().any(|existing| existing.eq_ignore_ascii_case(token)) {
            continue;
        }
        let sep = if headers.is_empty() { 0 } else { 2 };
        if *total_len + sep + token.len() > MAX_CORS_REQUEST_HEADERS_LEN {
            continue;
        }
        *total_len += sep + token.len();
        headers.push(token.to_string());
    }
}

fn sanitize_cors_request_headers(raw: &str) -> Option<String> {
    let mut headers = Vec::new();
    let mut total_len = 0;
    append_cors_request_headers(&mut headers, &mut total_len, raw);
    (!headers.is_empty()).then(|| headers.join(", "))
}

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

/// Reads one request with separate deadlines for the request head (request line and headers)
/// and for the body once valid headers finish.
#[cfg(test)]
pub(crate) fn read_request_with_timeouts(stream: &TcpStream, head_time: Duration, body_time: Duration) -> Result<Option<Request>, ReadError> {
    let mut pending = Vec::new();
    let whole = read_request_buffered(stream, &mut pending, head_time, body_time, crate::limits::MAX_BODY, |_| Ok(()), |_, _| Ok(()))?;
    Ok(whole.map(|(req, ())| req))
}

/// Reads a single strict CRLF-terminated line while updating the body read deadline before each refill.
fn chunk_line<R: BufRead>(r: &mut R, max_len: usize, too_large: (u16, &'static str), mut set_deadline: impl FnMut(&mut R)) -> Result<(Vec<u8>, usize), ReadError> {
    let mut line = Vec::new();
    loop {
        set_deadline(r);
        let avail = match r.fill_buf() {
            Ok([]) => return Err(ReadError::Refused(400, "the chunked body is cut off")),
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        };
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if line.len() + take > max_len {
                return Err(ReadError::Refused(too_large.0, too_large.1));
            }
            line.extend_from_slice(&avail[..take]);
            r.consume(take);
            break;
        }
        let n = avail.len();
        if line.len() + n > max_len {
            return Err(ReadError::Refused(too_large.0, too_large.1));
        }
        line.extend_from_slice(avail);
        r.consume(n);
    }
    let total = line.len();
    if total < 2 || line[total - 2] != b'\r' || line[total - 1] != b'\n' {
        return Err(ReadError::Refused(400, "malformed chunk CRLF"));
    }
    line.truncate(total - 2);
    Ok((line, total))
}

/// Parses a strict RFC 9112 chunk-size line (`1*HEXDIG [ chunk-ext ]`, no leading whitespace).
fn parse_chunk_size(line: &[u8]) -> Result<usize, ReadError> {
    let size_bytes = match line.iter().position(|&b| b == b';') {
        Some(semi) => {
            let mut s = &line[..semi];
            while let Some(&last) = s.last() {
                if last == b' ' || last == b'\t' {
                    s = &s[..s.len() - 1];
                } else {
                    break;
                }
            }
            s
        }
        None => line,
    };
    if size_bytes.is_empty() || !size_bytes.iter().all(|b| b.is_ascii_hexdigit()) {
        return Err(ReadError::Refused(400, "bad chunk size"));
    }
    let s = std::str::from_utf8(size_bytes).map_err(|_| ReadError::Refused(400, "bad chunk size"))?;
    usize::from_str_radix(s, 16).map_err(|_| ReadError::Refused(400, "bad chunk size"))
}

/// Reads `exact` bytes into `dst` while updating the body read deadline before each refill.
fn read_exact_timed<R: BufRead>(r: &mut R, dst: &mut Vec<u8>, mut remaining: usize, eof_msg: &'static str, mut set_deadline: impl FnMut(&mut R, usize)) -> Result<(), ReadError> {
    while remaining > 0 {
        set_deadline(r, dst.len());
        let n = match r.fill_buf() {
            Ok([]) => return Err(ReadError::Refused(400, eof_msg)),
            Ok(b) => {
                let n = b.len().min(remaining);
                dst.extend_from_slice(&b[..n]);
                n
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        };
        r.consume(n);
        remaining -= n;
    }
    Ok(())
}

/// Body framing parsed from the request head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyFraming {
    None,
    ContentLength(usize),
    Chunked,
}

/// Resumable HTTP/1.1 request body reader returned by [`read_head_buffered`].
///
/// Holds the buffered reader state (including any bytes read past the header terminator) so the
/// caller can validate the request head before reserving body memory, sending `100 Continue`, or
/// reading the body.
pub(crate) struct BodyReader<'a> {
    reader: BufReader<io::Chain<Cursor<Vec<u8>>, Timed<'a>>>,
    framing: BodyFraming,
    expect_continue: bool,
}

impl<'a> BodyReader<'a> {
    /// Returns `true` when the request head declared a non-empty body (`Content-Length > 0` or
    /// `Transfer-Encoding: chunked`).
    pub(crate) fn has_body(&self) -> bool {
        matches!(self.framing, BodyFraming::ContentLength(n) if n > 0) || matches!(self.framing, BodyFraming::Chunked)
    }

    fn drain_pending(reader: BufReader<io::Chain<Cursor<Vec<u8>>, Timed<'a>>>, pending: &mut Vec<u8>) -> io::Result<()> {
        let buf_rest = reader.buffer().to_vec();
        let (cursor, timed) = reader.into_inner().into_inner();
        let pos = cursor.position() as usize;
        let cur_inner = cursor.into_inner();
        pending.clear();
        pending.extend_from_slice(&buf_rest);
        if pos < cur_inner.len() {
            pending.extend_from_slice(&cur_inner[pos..]);
        }
        timed.stream.set_read_timeout(None)
    }

    /// Completes a request that has no declared body, preserving any pipelined bytes in `pending`
    /// for keep-alive reuse.
    pub(crate) fn finish_no_body(self, pending: &mut Vec<u8>) -> io::Result<()> {
        debug_assert!(!self.has_body());
        Self::drain_pending(self.reader, pending)
    }

    /// Discards the body reader without reading a declared body, clearing the socket read timeout.
    /// Callers must force `Connection: close` when discarding an unread body.
    pub(crate) fn discard(self) {
        let (_, timed) = self.reader.into_inner().into_inner();
        let _ = timed.stream.set_read_timeout(None);
    }

    /// Admits body resources, writes `HTTP/1.1 100 Continue` if requested, reads the complete body
    /// under `body_time` and `BODY_RATE`, and preserves any pipelined carry-over bytes in `pending`.
    pub(crate) fn read_body<G>(
        mut self,
        pending: &mut Vec<u8>,
        body_time: Duration,
        max_body: usize,
        admit: impl FnOnce(Option<usize>) -> Result<G, ReadError>,
        mut grow: impl FnMut(&mut G, usize) -> Result<(), ReadError>,
    ) -> Result<(Vec<u8>, G), ReadError> {
        let refused = |status, msg| Err(ReadError::Refused(status, msg));
        let mut held = match self.framing {
            BodyFraming::Chunked => admit(None)?,
            BodyFraming::ContentLength(len) => {
                if len > max_body {
                    return refused(413, "request body too large");
                }
                admit(Some(len))?
            }
            BodyFraming::None => admit(Some(0))?,
        };
        if self.expect_continue {
            send(self.reader.get_ref().get_ref().1.stream, b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        // Valid headers finished: from the short head deadline to the body's, which a body slower than BODY_RATE meets early.
        let start = Instant::now();
        let body = match self.framing {
            BodyFraming::Chunked => {
                let mut body = Vec::new();
                loop {
                    let got = body.len();
                    let (size_line, _) = chunk_line(&mut self.reader, MAX_LINE, (400, "chunk size line too large"), |reader| {
                        reader.get_mut().get_mut().1.until = start + body_time.min(slowest(got));
                    })?;
                    let chunk_size = parse_chunk_size(&size_line)?;
                    if chunk_size == 0 {
                        let mut trailer_lines = 0usize;
                        let mut trailer_room = MAX_HEAD;
                        loop {
                            let cap = MAX_LINE.min(trailer_room);
                            let got = body.len();
                            let (tline, raw_len) = chunk_line(&mut self.reader, cap, (431, "request trailers too large"), |reader| {
                                reader.get_mut().get_mut().1.until = start + body_time.min(slowest(got));
                            })?;
                            trailer_room -= raw_len;
                            if tline.is_empty() {
                                break;
                            }
                            trailer_lines += 1;
                            if trailer_lines > MAX_HEADERS {
                                return refused(431, "too many request trailers");
                            }
                        }
                        break;
                    }
                    if body.len().checked_add(chunk_size).is_none_or(|total| total > max_body) {
                        return refused(413, "request body too large");
                    }
                    grow(&mut held, chunk_size)?;
                    read_exact_timed(&mut self.reader, &mut body, chunk_size, "the chunked body is cut off", |reader, got| {
                        reader.get_mut().get_mut().1.until = start + body_time.min(slowest(got));
                    })?;
                    let mut crlf = Vec::with_capacity(2);
                    let got_after = body.len();
                    read_exact_timed(&mut self.reader, &mut crlf, 2, "the chunked body is cut off", |reader, _| {
                        reader.get_mut().get_mut().1.until = start + body_time.min(slowest(got_after));
                    })?;
                    if crlf != b"\r\n" {
                        return refused(400, "malformed chunk CRLF");
                    }
                }
                body
            }
            BodyFraming::ContentLength(len) => {
                // The buffer grows with what arrives, not with what the header claims.
                let mut body = Vec::with_capacity(len.min(1 << 20));
                while body.len() < len {
                    self.reader.get_mut().get_mut().1.until = start + body_time.min(slowest(body.len()));
                    let n = match self.reader.fill_buf() {
                        Ok([]) => return refused(400, "the request body is cut off"),
                        Ok(b) => {
                            let n = b.len().min(len - body.len());
                            body.extend_from_slice(&b[..n]);
                            n
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e.into()),
                    };
                    self.reader.consume(n);
                }
                body
            }
            BodyFraming::None => Vec::new(),
        };
        Self::drain_pending(self.reader, pending)?;
        Ok((body, held))
    }
}

/// Reads and validates one HTTP/1.1 request head (request line and headers) under `head_time`,
/// returning parsed head metadata (with an empty `body`) and a resumable [`BodyReader`] before
/// reserving body memory or writing `100 Continue`.
pub(crate) fn read_head_buffered<'a>(stream: &'a TcpStream, pending: &mut Vec<u8>, head_time: Duration, max_body: usize) -> Result<Option<(Request, BodyReader<'a>)>, ReadError> {
    let refused = |status, msg| Err(ReadError::Refused(status, msg));
    let mut r = BufReader::with_capacity(64 << 10, Cursor::new(std::mem::take(pending)).chain(Timed { stream, until: Instant::now() + head_time }));
    let mut room = MAX_HEAD;
    let Some(line) = head_line(&mut r, &mut room)? else { return Ok(None) };
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else { return refused(400, "bad request line") };
    let version = parts.next().unwrap_or("HTTP/1.1");
    let path = target.split('?').next().unwrap_or("").to_string();
    let mut len: Option<usize> = None;
    let mut saw_te = false;
    let mut chunked = false;
    let mut unsupported_te = false;
    let mut expect_continue = false;
    let mut expect_bad = false;
    let mut conn_close = false;
    let mut conn_keep_alive = false;
    let (mut origin, mut content_type, mut content_encoding, mut host) = (None, None, None::<String>, None);
    let (mut priority, mut subagent, mut client, mut request_id) = (None, None, None, None);
    let mut cors_req_headers = Vec::new();
    let mut cors_req_headers_len = 0usize;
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
            saw_te = true;
            let mut any = false;
            for token in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                any = true;
                if token.eq_ignore_ascii_case("chunked") {
                    if chunked {
                        return refused(400, "duplicate chunked transfer-encoding");
                    }
                    chunked = true;
                } else {
                    unsupported_te = true;
                }
            }
            if !any {
                return refused(400, "bad transfer-encoding");
            }
        } else if k.eq_ignore_ascii_case("expect") {
            if v.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            } else {
                expect_bad = true;
            }
        } else if k.eq_ignore_ascii_case("content-encoding") {
            match &mut content_encoding {
                Some(existing) => {
                    existing.push_str(", ");
                    existing.push_str(v);
                }
                None => content_encoding = Some(v.to_string()),
            }
        } else if k.eq_ignore_ascii_case("connection") {
            for token in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if token.eq_ignore_ascii_case("close") {
                    conn_close = true;
                } else if token.eq_ignore_ascii_case("keep-alive") {
                    conn_keep_alive = true;
                }
            }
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
        } else if k.eq_ignore_ascii_case("access-control-request-headers") {
            append_cors_request_headers(&mut cors_req_headers, &mut cors_req_headers_len, v);
        }
    }
    // RFC 9112 6.3: reject conflicting Transfer-Encoding and Content-Length to prevent request smuggling.
    if saw_te && len.is_some() {
        return refused(400, "request cannot have both Content-Length and Transfer-Encoding");
    }
    if unsupported_te {
        return refused(501, "unsupported transfer-encoding: only chunked is supported");
    }
    if expect_bad {
        return refused(417, "expectation failed: only 100-continue is supported");
    }
    let framing = if chunked {
        BodyFraming::Chunked
    } else {
        let len = len.unwrap_or(0);
        if len > max_body {
            return refused(413, "request body too large");
        }
        if len == 0 {
            BodyFraming::None
        } else {
            BodyFraming::ContentLength(len)
        }
    };
    let keep_alive = !conn_close && (version.eq_ignore_ascii_case("HTTP/1.1") || (version.eq_ignore_ascii_case("HTTP/1.0") && conn_keep_alive));
    let cors_request_headers = (!cors_req_headers.is_empty()).then(|| cors_req_headers.join(", "));
    let req = Request { method: method.to_string(), path, body: Vec::new(), origin, host, content_type, content_encoding, keep_alive, priority, subagent, client, request_id, cors_request_headers };
    Ok(Some((req, BodyReader { reader: r, framing, expect_continue })))
}

/// Reads one request with separate head and body deadlines, bodies of at most `max_body` bytes,
/// and carry-over buffer `pending` for persistent connections. Once the head is in, `admit`
/// receives `Some(len)` for `Content-Length` or `None` for `Transfer-Encoding: chunked`, and
/// `grow` reserves incremental chunk bytes.
#[cfg(test)]
pub(crate) fn read_request_buffered<G>(
    stream: &TcpStream,
    pending: &mut Vec<u8>,
    head_time: Duration,
    body_time: Duration,
    max_body: usize,
    admit: impl FnOnce(Option<usize>) -> Result<G, ReadError>,
    grow: impl FnMut(&mut G, usize) -> Result<(), ReadError>,
) -> Result<Option<(Request, G)>, ReadError> {
    let Some((mut req, reader)) = read_head_buffered(stream, pending, head_time, max_body)? else {
        return Ok(None);
    };
    let (body, held) = reader.read_body(pending, body_time, max_body, admit, grow)?;
    req.body = body;
    Ok(Some((req, held)))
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
fn send(stream: &TcpStream, bytes: &[u8]) -> io::Result<()> {
    send_parts(stream, &[bytes])
}

fn send_parts(stream: &TcpStream, parts: &[&[u8]]) -> io::Result<()> {
    let Some(limit) = stream.write_timeout()? else {
        return parts.iter().try_for_each(|part| (&*stream).write_all(part));
    };
    let start = Instant::now();
    stream.set_nonblocking(true)?;
    let result = write_parts(stream, parts, start, limit, || {});
    stream.set_nonblocking(false)?;
    result
}

fn write_parts(stream: &TcpStream, parts: &[&[u8]], start: Instant, limit: Duration, mut stalled: impl FnMut()) -> io::Result<()> {
    parts.iter().try_for_each(|part| {
        let mut rest = *part;
        while !rest.is_empty() {
            let left = limit.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            match (&*stream).write(rest) {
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
        self.check(stream, false, |s, b| send(s, b))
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
        // A later HTTP request may arrive while generation is pending. Leave it for the buffered reader.
        let reusable = !self.streaming && RESPONSE.with(|r| r.borrow().keep_alive);
        let result = if reusable {
            stream.peek(&mut [0; 1])
        } else {
            // On a closing connection discard trailing bytes so they cannot hide EOF.
            let mut buf = [0; 1024];
            loop {
                match stream.read(&mut buf) {
                    Ok(n) if n > 0 && self.extra <= MAX_EXTRA => self.extra += n,
                    r => break r,
                }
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
            Ok(_) => !reusable,
            Err(e) => !matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted),
        }
    }

    pub(crate) fn respond_json(&self, stream: &mut TcpStream, status: u16, value: &serde_json::Value) -> io::Result<()> {
        self.respond_json_with_retry(stream, status, value, None)
    }

    pub(crate) fn respond_json_with_retry(&self, stream: &mut TcpStream, status: u16, value: &serde_json::Value, retry_after: Option<u32>) -> io::Result<()> {
        let extra = extra_headers(self.cors_origin.as_deref(), retry_after);
        if self.streaming || self.saw_eof || self.extra != 0 {
            RESPONSE.with(|r| r.borrow_mut().keep_alive = false);
        }
        write_response(stream, status, "application/json", value.to_string().as_bytes(), false, self.saw_eof && !self.streaming, &extra)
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
        417 => "Expectation Failed",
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
        Some(origin) => format!("Access-Control-Allow-Origin: {origin}\r\nAccess-Control-Expose-Headers: x-request-id\r\nVary: Origin\r\n"),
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
    write_response(stream, status, content_type, body, false, false, "")
}

pub(crate) fn respond_with_cors(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8], cors_origin: Option<&str>) -> io::Result<()> {
    respond_opt_body(stream, status, content_type, body, cors_origin, false)
}

pub(crate) fn respond_opt_body(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8], cors_origin: Option<&str>, head_only: bool) -> io::Result<()> {
    let extra = cors_headers(cors_origin);
    write_response(stream, status, content_type, body, head_only, false, &extra)
}

pub(crate) fn respond_preflight(stream: &mut TcpStream, cors_origin: &str, requested_headers: Option<&str>) -> io::Result<()> {
    let sanitized = requested_headers.and_then(sanitize_cors_request_headers);
    let allow_headers = sanitized.as_deref().unwrap_or(DEFAULT_CORS_ALLOW_HEADERS);
    let extra = format!(
        "Access-Control-Allow-Origin: {cors_origin}\r\nVary: Origin, Access-Control-Request-Headers\r\nAccess-Control-Allow-Methods: GET, HEAD, POST, OPTIONS\r\nAccess-Control-Allow-Headers: {allow_headers}\r\nAccess-Control-Max-Age: {CORS_PREFLIGHT_MAX_AGE_SECS}\r\n"
    );
    write_response(stream, 200, "text/plain", b"", false, false, &extra)
}

// A connection is served synchronously by one HTTP thread. Limit the options to one
// dispatch, including error replies, and only reuse the socket after a complete write.
#[derive(Default)]
struct ResponseOptions {
    head_only: bool,
    keep_alive: bool,
    reusable: bool,
    request_id: Option<String>,
}

thread_local! {
    static RESPONSE: std::cell::RefCell<ResponseOptions> = const {
        std::cell::RefCell::new(ResponseOptions { head_only: false, keep_alive: false, reusable: false, request_id: None })
    };
}

pub(crate) fn with_response_options<T>(head_only: bool, keep_alive: bool, request_id: Option<String>, dispatch: impl FnOnce() -> T) -> (T, bool) {
    struct Restore(Option<ResponseOptions>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(prev) = self.0.take() {
                RESPONSE.with(|r| r.replace(prev));
            }
        }
    }
    let prev = RESPONSE.with(|r| r.replace(ResponseOptions { head_only, keep_alive, reusable: false, request_id }));
    let _restore = Restore(Some(prev));
    let result = dispatch();
    let reusable = RESPONSE.with(|r| r.borrow().reusable);
    (result, reusable)
}

fn request_id_header(request_id: Option<&str>) -> String {
    match request_id {
        Some(id) if !id.is_empty() => format!("x-request-id: {id}\r\n"),
        _ => String::new(),
    }
}

fn write_response(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8], head_only: bool, prefix_sent: bool, extra_headers: &str) -> io::Result<()> {
    let (opt_head_only, opt_keep_alive, req_id_hdr) = RESPONSE.with(|r| {
        let opt = r.borrow();
        (opt.head_only, opt.keep_alive, request_id_header(opt.request_id.as_deref()))
    });
    let prefix = if prefix_sent { "" } else { STATUS_PREFIX };
    let reusable = opt_keep_alive && status < 400 && !prefix_sent;
    let conn = if reusable { "keep-alive" } else { "close" };
    let head = format!("{prefix}{status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {conn}\r\n{req_id_hdr}{extra_headers}\r\n", reason(status), body.len());
    if head_only || opt_head_only {
        send(stream, head.as_bytes())?;
    } else {
        send_parts(stream, &[head.as_bytes(), body])?;
    }
    RESPONSE.with(|r| r.borrow_mut().reusable = reusable);
    Ok(())
}

pub fn respond_json(stream: &mut TcpStream, status: u16, v: &serde_json::Value) -> io::Result<()> {
    respond(stream, status, "application/json", v.to_string().as_bytes())
}

pub(crate) fn respond_json_with_cors(stream: &mut TcpStream, status: u16, v: &serde_json::Value, cors_origin: Option<&str>) -> io::Result<()> {
    respond_json_opt_body(stream, status, v, cors_origin, false)
}

pub(crate) fn respond_json_with_headers(stream: &mut TcpStream, status: u16, v: &serde_json::Value, cors_origin: Option<&str>, retry_after: Option<u32>, head_only: bool) -> io::Result<()> {
    let extra = extra_headers(cors_origin, retry_after);
    write_response(stream, status, "application/json", v.to_string().as_bytes(), head_only, false, &extra)
}

pub(crate) fn respond_json_opt_body(stream: &mut TcpStream, status: u16, v: &serde_json::Value, cors_origin: Option<&str>, head_only: bool) -> io::Result<()> {
    respond_json_with_headers(stream, status, v, cors_origin, None, head_only)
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
        415 => "unsupported_media_type",
        417 => "expectation_failed",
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
    respond_error_opt_body(stream, status, msg, cors_origin, false)
}

pub(crate) fn respond_error_typed(stream: &mut TcpStream, status: u16, code: &str, msg: &str, cors_origin: Option<&str>, retry_after: Option<u32>) -> io::Result<()> {
    respond_json_with_headers(stream, status, &error_body_with_code(status, code, msg), cors_origin, retry_after, false)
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

pub(crate) fn respond_error_opt_body(stream: &mut TcpStream, status: u16, msg: &str, cors_origin: Option<&str>, head_only: bool) -> io::Result<()> {
    respond_json_opt_body(stream, status, &error_body(status, msg), cors_origin, head_only)
}

pub(crate) fn respond_method_not_allowed(stream: &mut TcpStream, allow: &[&str], cors_origin: Option<&str>, head_only: bool) -> io::Result<()> {
    let mut extra = format!("Allow: {}\r\n", allow.join(", "));
    extra.push_str(&cors_headers(cors_origin));
    let body = error_body(405, "method not allowed").to_string();
    write_response(stream, 405, "application/json", body.as_bytes(), head_only, false, &extra)
}

pub(crate) fn sse_start_with_cors(stream: &mut TcpStream, cors_origin: Option<&str>) -> io::Result<()> {
    let req_id_hdr = RESPONSE.with(|r| request_id_header(r.borrow().request_id.as_deref()));
    let extra = cors_headers(cors_origin);
    let head = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{req_id_hdr}{extra}\r\n");
    send(stream, head.as_bytes())
}

pub fn sse_send(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    send(stream, format!("data: {data}\n\n").as_bytes())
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
        let r = read_request_with_timeouts(&server, HEAD_READ_TIME, READ_TIME);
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

        let sse_default = capture_response(|s| sse_start_with_cors(s, None));
        assert!(sse_default.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(!sse_default.contains("Access-Control-Allow-Origin"), "{sse_default}");
        assert!(!sse_default.contains("Vary: Origin"), "{sse_default}");

        let with_origin = capture_response(|s| respond_with_cors(s, 200, "text/plain", b"ok", Some("https://ui.example")));
        assert!(with_origin.contains("\r\nAccess-Control-Allow-Origin: https://ui.example\r\n"), "{with_origin}");
        assert!(with_origin.contains("\r\nAccess-Control-Expose-Headers: x-request-id\r\n"), "{with_origin}");
        assert!(with_origin.contains("\r\nVary: Origin\r\n"), "{with_origin}");

        let sse_origin = capture_response(|s| sse_start_with_cors(s, Some("https://ui.example")));
        assert!(sse_origin.contains("\r\nAccess-Control-Allow-Origin: https://ui.example\r\n"), "{sse_origin}");
        assert!(sse_origin.contains("\r\nAccess-Control-Expose-Headers: x-request-id\r\n"), "{sse_origin}");
        assert!(sse_origin.contains("\r\nVary: Origin\r\n"), "{sse_origin}");

        let preflight = capture_response(|s| respond_preflight(s, "https://ui.example", None));
        assert!(preflight.contains("\r\nAccess-Control-Allow-Origin: https://ui.example\r\n"), "{preflight}");
        assert!(preflight.contains("\r\nVary: Origin, Access-Control-Request-Headers\r\n"), "{preflight}");
        assert!(preflight.contains("\r\nAccess-Control-Allow-Methods: GET, HEAD, POST, OPTIONS\r\n"), "{preflight}");
        assert!(preflight.contains("\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-astral-priority, x-openai-subagent, x-request-id\r\n"), "{preflight}");
        assert!(preflight.contains("\r\nAccess-Control-Max-Age: 600\r\n"), "{preflight}");

        let preflight_reflected = capture_response(|s| respond_preflight(s, "https://ui.example", Some("authorization, content-type, x-stainless-lang, bad header, x-injected\r\nEvil: 1")));
        assert!(preflight_reflected.contains("\r\nVary: Origin, Access-Control-Request-Headers\r\n"), "{preflight_reflected}");
        assert!(preflight_reflected.contains("\r\nAccess-Control-Allow-Headers: authorization, content-type, x-stainless-lang\r\n"), "{preflight_reflected}");
        assert!(preflight_reflected.contains("\r\nAccess-Control-Max-Age: 600\r\n"), "{preflight_reflected}");
        assert!(!preflight_reflected.contains("Evil:"), "{preflight_reflected}");

        let preflight_all_invalid = capture_response(|s| respond_preflight(s, "https://ui.example", Some("bad header, x:y, \x07")));
        assert!(preflight_all_invalid.contains("\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-astral-priority, x-openai-subagent, x-request-id\r\n"), "{preflight_all_invalid}");
    }

    #[test]
    fn access_control_request_headers_are_combined_sanitized_and_bounded() {
        let single = read(b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: a\r\nOrigin: https://ui.example\r\nAccess-Control-Request-Headers: authorization, content-type, x-stainless-lang\r\n\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(single.cors_request_headers.as_deref(), Some("authorization, content-type, x-stainless-lang"));

        let repeated = read(
            b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: a\r\nOrigin: https://ui.example\r\nAccess-Control-Request-Headers: authorization, content-type\r\naccess-control-request-headers: Content-Type, x-stainless-os, openai-organization\r\n\r\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(repeated.cors_request_headers.as_deref(), Some("authorization, content-type, x-stainless-os, openai-organization"));

        let malformed =
            read(b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: a\r\nAccess-Control-Request-Headers: , valid-header, bad header, x\x07ctrl, x:colon, x/slash, x\x7fdel, caf\xc3\xa9, x-ok_2\r\n\r\n")
                .unwrap()
                .unwrap();
        assert_eq!(malformed.cors_request_headers.as_deref(), Some("valid-header, x-ok_2"));

        let only_invalid = read(b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: a\r\nAccess-Control-Request-Headers: bad header, a:b, \x00\r\n\r\n").unwrap().unwrap();
        assert_eq!(only_invalid.cors_request_headers, None);

        // Token count cap.
        let many_tokens = (0..80).map(|i| format!("x-h-{i}")).collect::<Vec<_>>().join(", ");
        let wire = format!("OPTIONS /v1/models HTTP/1.1\r\nHost: a\r\nAccess-Control-Request-Headers: {many_tokens}\r\n\r\n");
        let capped_count = read(wire.as_bytes()).unwrap().unwrap();
        let parsed: Vec<&str> = capped_count.cors_request_headers.as_deref().unwrap().split(", ").collect();
        assert_eq!(parsed.len(), MAX_CORS_REQUEST_HEADERS);
        assert_eq!(parsed[0], "x-h-0");
        assert_eq!(parsed[MAX_CORS_REQUEST_HEADERS - 1], "x-h-63");

        // Total byte length cap.
        let long_tokens = (0..40).map(|i| format!("x-{i:02}-{}", "a".repeat(150))).collect::<Vec<_>>().join(", ");
        let wire = format!("OPTIONS /v1/models HTTP/1.1\r\nHost: a\r\nAccess-Control-Request-Headers: {long_tokens}\r\n\r\n");
        let capped_len = read(wire.as_bytes()).unwrap().unwrap();
        let joined = capped_len.cors_request_headers.as_deref().unwrap();
        assert!(joined.len() <= MAX_CORS_REQUEST_HEADERS_LEN, "len={}", joined.len());
        assert!(!joined.is_empty());
    }

    #[test]
    fn incoming_request_id_is_sanitized_and_capped() {
        let req = read(b"GET /health HTTP/1.1\r\nHost: a\r\nX-Request-Id: req-\x07\x1b-123\r\n\r\n").unwrap().unwrap();
        assert_eq!(req.request_id.as_deref(), Some("req--123"));

        let long_id = "a".repeat(100);
        let wire = format!("GET /health HTTP/1.1\r\nHost: a\r\nX-Request-Id: {long_id}\r\n\r\n");
        let req = read(wire.as_bytes()).unwrap().unwrap();
        assert_eq!(req.request_id.as_deref(), Some("a".repeat(64).as_str()));

        let req = read(b"GET /health HTTP/1.1\r\nHost: a\r\nX-Request-Id: \x00\x1f\r\n\r\n").unwrap().unwrap();
        assert_eq!(req.request_id, None);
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
            ("unsupported transfer-encoding", "POST / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n", 501),
            ("chunked with content-length", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n", 400),
            ("unsupported expect", "POST / HTTP/1.1\r\nExpect: something-else\r\nContent-Length: 0\r\n\r\n", 417),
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
    fn chunk_deadline_advances_with_each_refill_and_stays_capped() {
        let mut reader = BufReader::with_capacity(2, Cursor::new(b"abcdef\r\n"));
        let mut body = Vec::new();
        let mut deadlines = Vec::new();
        let limit = slowest(3);
        read_exact_timed(&mut reader, &mut body, 6, "short chunk", |_, got| deadlines.push(limit.min(slowest(got)))).unwrap();
        assert_eq!(deadlines, [BODY_GRACE, slowest(2), limit]);
        assert_eq!(body, b"abcdef");
        assert_eq!(reader.fill_buf().unwrap(), b"\r\n");
    }

    #[test]
    fn pending_keep_alive_response_preserves_the_next_request() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let timeout = Duration::from_secs(2);
        server.set_read_timeout(Some(timeout)).unwrap();
        let body = "x".repeat(3 * MAX_EXTRA);
        let (_, reusable) = with_response_options(false, true, None, || {
            let mut pending = PendingResponse::new(false, None);
            // This request arrives after the initial read, so none of its bytes are in the parser's buffer.
            write!(client, "POST /tokenize HTTP/1.1\r\nHost: a\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            assert_eq!(server.peek(&mut [0; 1]).unwrap(), 1);
            for _ in 0..2 {
                assert!(!pending.client_disconnected(&mut server));
            }
            pending.respond_json(&mut server, 200, &serde_json::json!({})).unwrap();
        });
        assert!(reusable);
        let next = read_request_with_timeouts(&server, timeout, timeout).unwrap().unwrap();
        assert_eq!(next.path, "/tokenize");
        assert_eq!(next.body, body.as_bytes());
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
        assert_eq!(send(&server, &body).unwrap_err().kind(), io::ErrorKind::TimedOut);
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

    #[test]
    fn chunked_bodies_are_decoded_strictly() {
        // Valid single chunk, multi-chunk (mixed hex case), chunk extensions, trailers, and empty chunked body.
        let req = read(b"POST /v1/completions HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6;ext=1\r\n world\r\n0;last=yes\r\nX-Trailer: ok\r\n\r\n").unwrap().unwrap();
        assert_eq!(req.body, b"hello world");

        let req = read(b"POST /v1/completions HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: CHUNKED\r\n\r\na\r\n0123456789\r\nA\r\nabcdefghij\r\n0\r\n\r\n").unwrap().unwrap();
        assert_eq!(req.body, b"0123456789abcdefghij");

        let req = read(b"POST /v1/completions HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n").unwrap().unwrap();
        assert!(req.body.is_empty());

        // Malformed chunked framing and anti-smuggling cases.
        for (name, wire, want) in [
            ("non-hex size", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nxyz\r\n", 400),
            ("leading space in size", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n 5\r\nhello\r\n0\r\n\r\n", 400),
            ("empty size line", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\r\n", 400),
            ("overflow size", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffffffff\r\n", 400),
            ("bare LF after size", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\nhello\r\n0\r\n\r\n", 400),
            ("bare LF after data", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\n0\r\n\r\n", 400),
            ("bad CRLF after data", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhelloXX0\r\n\r\n", 400),
            ("truncated data", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhel", 400),
            ("truncated trailers", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-Trailer: 1\r\n", 400),
            ("duplicate chunked", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked, chunked\r\n\r\n0\r\n\r\n", 400),
            ("empty transfer-encoding", "POST / HTTP/1.1\r\nTransfer-Encoding: \r\n\r\n", 400),
            ("TE + CL conflict (chunked)", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n5\r\nhello\r\n0\r\n\r\n", 400),
            ("TE + CL conflict (gzip)", "POST / HTTP/1.1\r\nTransfer-Encoding: gzip\r\nContent-Length: 5\r\n\r\nhello", 400),
            ("unsupported coding", "POST / HTTP/1.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n", 501),
        ] {
            assert_eq!(status(wire.as_bytes()), Some(want), "{name}");
        }

        // Chunked body exceeding max_body is rejected with 413.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let sender = std::thread::spawn(move || {
            let _ = client.write_all(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n5\r\nefghi\r\n0\r\n\r\n");
            let _ = client.shutdown(std::net::Shutdown::Write);
            client
        });
        let mut pending = Vec::new();
        let err = read_request_buffered(&server, &mut pending, HEAD_READ_TIME, READ_TIME, 8, |_| Ok(()), |_, _| Ok(())).err().unwrap();
        assert!(matches!(err, ReadError::Refused(413, _)), "{err:?}");
        drop(server);
        sender.join().unwrap();
    }

    #[test]
    fn expect_100_continue_writes_interim_response_before_body() {
        for (name, head, body, want_body) in [
            ("content-length", b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n".as_slice(), b"hello".as_slice(), b"hello".as_slice()),
            (
                "chunked",
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-Continue\r\nTransfer-Encoding: chunked\r\n\r\n".as_slice(),
                b"5\r\nhello\r\n0\r\n\r\n".as_slice(),
                b"hello".as_slice(),
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let (server, _) = listener.accept().unwrap();
            let sender = std::thread::spawn(move || {
                client.write_all(head).unwrap();
                let mut interim = [0u8; 25];
                client.read_exact(&mut interim).unwrap();
                assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n", "{name}");
                client.write_all(body).unwrap();
                client
            });
            let req = read_request_with_timeouts(&server, Duration::from_secs(2), Duration::from_secs(2)).unwrap().unwrap();
            assert_eq!(req.body.as_slice(), want_body, "{name}");
            drop(server);
            sender.join().unwrap();
        }

        // Oversized request with Expect: 100-continue is refused with 413 without sending 100 Continue.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let (server, _) = listener.accept().unwrap();
        let sender = std::thread::spawn(move || {
            client.write_all(b"POST / HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 100\r\n\r\n").unwrap();
            let mut buf = Vec::new();
            let _ = client.read_to_end(&mut buf);
            buf
        });
        let mut pending = Vec::new();
        let err = read_request_buffered(&server, &mut pending, HEAD_READ_TIME, READ_TIME, 10, |_| Ok(()), |_, _| Ok(())).err().unwrap();
        assert!(matches!(err, ReadError::Refused(413, _)), "{err:?}");
        drop(server);
        assert!(sender.join().unwrap().is_empty(), "must not send 100 Continue on refused request");
    }

    #[test]
    fn content_encoding_and_keep_alive_headers_are_parsed() {
        let req = read(b"POST /v1/completions HTTP/1.1\r\nHost: a\r\nContent-Encoding: gzip\r\nContent-Length: 0\r\n\r\n").unwrap().unwrap();
        assert_eq!(req.content_encoding.as_deref(), Some("gzip"));
        assert!(req.keep_alive);

        let req = read(b"GET /health HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\r\n").unwrap().unwrap();
        assert!(!req.keep_alive);

        let req = read(b"GET /health HTTP/1.0\r\nHost: a\r\n\r\n").unwrap().unwrap();
        assert!(!req.keep_alive);

        let req = read(b"GET /health HTTP/1.0\r\nHost: a\r\nConnection: keep-alive\r\n\r\n").unwrap().unwrap();
        assert!(req.keep_alive);
    }

    #[test]
    fn request_options_reset_and_only_successful_writes_allow_reuse() {
        let (wire, reuse) = with_response_options(true, true, Some("req-ok-1".into()), || capture_response(|s| respond(s, 200, "text/plain", b"ok")));
        assert!(reuse);
        assert!(wire.contains("Connection: keep-alive\r\n"));
        assert!(wire.contains("x-request-id: req-ok-1\r\n"), "{wire}");
        assert!(wire.ends_with("\r\n\r\n"));
        let (err, reuse) = with_response_options(true, true, Some("req-err-2".into()), || capture_response(|s| respond_error_typed(s, 503, "server_is_overloaded", "busy", None, Some(1))));
        assert!(!reuse);
        assert!(err.contains("Retry-After: 1\r\n"));
        assert!(err.contains("x-request-id: req-err-2\r\n"), "{err}");
        assert!(err.ends_with("\r\n\r\n"));
        let (sse, _) = with_response_options(false, false, Some("req-sse-3".into()), || capture_response(|s| sse_start_with_cors(s, Some("https://ui.example"))));
        assert!(sse.contains("x-request-id: req-sse-3\r\n"), "{sse}");
        assert!(sse.contains("Access-Control-Expose-Headers: x-request-id\r\n"), "{sse}");
        let (_, reuse) = with_response_options(false, true, None, || ());
        assert!(!reuse);
        let wire = capture_response(|s| respond(s, 200, "text/plain", b"ok"));
        assert!(wire.contains("Connection: close\r\n"));
        assert!(!wire.contains("x-request-id:"), "request_id leaked after scope exit: {wire}");
        assert!(wire.ends_with("\r\n\r\nok"));
    }

    #[test]
    fn head_only_and_method_not_allowed_emit_exact_headers() {
        let head_ok = capture_response(|s| respond_opt_body(s, 200, "text/plain", b"ready", None, true));
        let (head, body) = head_ok.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
        assert!(head.contains("\r\nContent-Type: text/plain\r\n"), "{head}");
        assert!(head.contains("\r\nContent-Length: 5\r\n"), "{head}");
        assert!(body.is_empty(), "{body}");

        let err_405 = capture_response(|s| respond_method_not_allowed(s, &["GET", "HEAD"], Some("https://ui.example"), false));
        let (head, body) = err_405.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"), "{head}");
        assert!(head.contains("\r\nAllow: GET, HEAD\r\n"), "{head}");
        assert!(head.contains("\r\nAccess-Control-Allow-Origin: https://ui.example\r\n"), "{head}");
        assert!(body.contains("\"method_not_allowed\""), "{body}");

        let head_405 = capture_response(|s| respond_method_not_allowed(s, &["POST"], None, true));
        let (head, body) = head_405.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"), "{head}");
        assert!(head.lines().any(|l| l == "Allow: POST"), "{head}");
        assert!(body.is_empty(), "{body}");
    }

    #[test]
    fn read_head_defers_100_continue_and_preserves_pipelined_bytes() {
        // 1. read_head_buffered parses head metadata and defers 100 Continue until read_body.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let (server, _) = listener.accept().unwrap();
        client.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n").unwrap();
        let mut pending = Vec::new();
        let (req, reader) = read_head_buffered(&server, &mut pending, HEAD_READ_TIME, crate::limits::MAX_BODY).unwrap().unwrap();
        assert_eq!((req.method.as_str(), req.path.as_str()), ("POST", "/v1/completions"));
        assert!(req.body.is_empty());
        assert!(reader.has_body());
        client.set_nonblocking(true).unwrap();
        assert_eq!(client.peek(&mut [0; 1]).unwrap_err().kind(), io::ErrorKind::WouldBlock, "must not send 100 Continue during head read");
        client.set_nonblocking(false).unwrap();
        reader.discard();
        drop(server);
        let mut trailing = Vec::new();
        client.read_to_end(&mut trailing).unwrap();
        assert!(trailing.is_empty(), "discarded reader must not send 100 Continue: {trailing:?}");

        // 2. finish_no_body preserves pipelined follow-up request bytes in pending.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        client.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\nGET /ready HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
        let mut pending = Vec::new();
        let (req1, reader1) = read_head_buffered(&server, &mut pending, HEAD_READ_TIME, crate::limits::MAX_BODY).unwrap().unwrap();
        assert_eq!((req1.method.as_str(), req1.path.as_str()), ("GET", "/health"));
        assert!(!reader1.has_body());
        reader1.finish_no_body(&mut pending).unwrap();
        assert!(!pending.is_empty(), "pipelined second request must be carried over");
        let (req2, reader2) = read_head_buffered(&server, &mut pending, HEAD_READ_TIME, crate::limits::MAX_BODY).unwrap().unwrap();
        assert_eq!((req2.method.as_str(), req2.path.as_str()), ("GET", "/ready"));
        assert!(!reader2.has_body());
        reader2.finish_no_body(&mut pending).unwrap();
        assert!(pending.is_empty());
    }
}
