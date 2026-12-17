// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! A minimal HTTP/1.1 layer on `std::net`: one request per connection (`Connection: close`),
//! `Content-Length` bodies, plain responses and Server-Sent Events.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;

/// Largest request body accepted (prompts are text; 64 MB is far beyond any context).
const MAX_BODY: usize = 64 << 20;

pub struct Request {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
    /// Q4-25: the scheduling headers kept (at most 64 characters each): `x-astral-priority` and Codex's `x-openai-subagent`.
    pub priority: Option<String>,
    pub subagent: Option<String>,
}

/// Reads one request. `Ok(None)` when the client closed the connection before sending one.
pub fn read_request(stream: &TcpStream) -> io::Result<Option<Request>> {
    let mut r = BufReader::new(stream);
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let (method, target) = match (parts.next(), parts.next()) {
        (Some(m), Some(t)) => (m.to_string(), t.to_string()),
        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad request line")),
    };
    let path = target.split('?').next().unwrap_or("").to_string();
    let mut len = 0usize;
    let (mut priority, mut subagent) = (None, None);
    let keep = |v: &str| v.trim().chars().take(64).collect::<String>();
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 {
            break;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad content-length"))?;
            } else if k.trim().eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "chunked request bodies are not supported"));
            } else if k.trim().eq_ignore_ascii_case("x-astral-priority") {
                priority = Some(keep(v));
            } else if k.trim().eq_ignore_ascii_case("x-openai-subagent") {
                subagent = Some(keep(v));
            }
        }
    }
    if len > MAX_BODY {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "request body too large"));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok(Some(Request { method, path, body, priority, subagent }))
}

const STATUS_PREFIX: &str = "HTTP/1.1 ";

/// Tracks the reply while generation is pending, including any bytes sent to probe a read EOF.
pub(crate) struct PendingResponse {
    streaming: bool,
    saw_eof: bool,
}

impl PendingResponse {
    pub(crate) fn new(streaming: bool) -> Self {
        Self { streaming, saw_eof: false }
    }

    pub(crate) fn client_disconnected(&mut self, stream: &mut TcpStream) -> bool {
        if !matches!(stream.take_error(), Ok(None)) {
            return true;
        }
        if self.saw_eof {
            return false;
        }
        if stream.set_read_timeout(Some(std::time::Duration::from_millis(1))).is_err() {
            return true;
        }
        let result = stream.peek(&mut [0; 1]);
        let _ = stream.set_read_timeout(None);
        match result {
            Ok(0) => {
                // A FIN also arrives when the client shuts down its write half. Sending valid
                // response bytes lets TCP report a reset if the peer has abandoned the socket.
                self.saw_eof = true;
                let probe = if self.streaming { b":\n\n".as_slice() } else { STATUS_PREFIX.as_bytes() };
                stream.write_all(probe).is_err()
            }
            Ok(_) => false,
            Err(e) => !matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted),
        }
    }

    pub(crate) fn respond_json(&self, stream: &mut TcpStream, status: u16, value: &serde_json::Value) -> io::Result<()> {
        write_response(stream, status, "application/json", value.to_string().as_bytes(), self.saw_eof && !self.streaming)
    }

    pub(crate) fn respond_error(&self, stream: &mut TcpStream, status: u16, msg: &str) -> io::Result<()> {
        self.respond_json(stream, status, &error_body(status, msg))
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "",
    }
}

pub fn respond(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) -> io::Result<()> {
    write_response(stream, status, content_type, body, false)
}

fn write_response(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8], prefix_sent: bool) -> io::Result<()> {
    let prefix = if prefix_sent { "" } else { STATUS_PREFIX };
    let head = format!("{prefix}{status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n", reason(status), body.len());
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

pub fn respond_json(stream: &mut TcpStream, status: u16, v: &serde_json::Value) -> io::Result<()> {
    respond(stream, status, "application/json", v.to_string().as_bytes())
}

/// OpenAI-style error body.
fn error_body(status: u16, msg: &str) -> serde_json::Value {
    let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
    serde_json::json!({ "error": { "message": msg, "type": kind, "code": status } })
}

pub fn respond_error(stream: &mut TcpStream, status: u16, msg: &str) -> io::Result<()> {
    respond_json(stream, status, &error_body(status, msg))
}

pub fn sse_start(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n")?;
    stream.flush()
}

/// A named Server-Sent Event: an `event:` line, then the data (one JSON line), in one write.
pub fn sse_event(stream: &mut TcpStream, event: &str, data: &str) -> io::Result<()> {
    stream.write_all(format!("event: {event}\ndata: {data}\n\n").as_bytes())?;
    stream.flush()
}

pub fn sse_send(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}
