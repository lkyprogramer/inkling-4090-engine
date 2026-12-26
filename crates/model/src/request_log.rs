// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Opt-in JSONL observations from the serving worker. Timings are host intervals.

use serde_json::{json, Value};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The file ends at this size without a setting (`ASTRAL_REQUEST_LOG_MIB`).
const MAX_MIB: u64 = 1024;

struct Out {
    file: BufWriter<File>,
    /// Bytes that still fit.
    left: u64,
}

#[derive(Clone)]
pub struct RequestLog(Arc<Mutex<Option<Out>>>);

impl RequestLog {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mib = match astral_core::settings::var("ASTRAL_REQUEST_LOG_MIB") {
            Ok(v) => v.parse().ok().filter(|&n: &u64| n > 0).ok_or_else(|| io::Error::other(format!("ASTRAL_REQUEST_LOG_MIB={v}: a positive integer")))?,
            Err(_) => MAX_MIB,
        };
        Self::with_max(path, mib.saturating_mul(1 << 20))
    }

    fn with_max(path: &Path, max: u64) -> io::Result<Self> {
        let file = astral_core::private::append(path)?;
        let left = max.saturating_sub(file.metadata()?.len());
        Ok(Self(Arc::new(Mutex::new(Some(Out { file: BufWriter::new(file), left })))))
    }

    /// Availability of logging is independent of worker activity.
    pub fn recording(&self) -> bool {
        self.0.lock().is_ok_and(|out| out.as_ref().is_some_and(|o| o.left > 0))
    }

    pub fn request(&self, boot: u64, id: &str) -> RequestTrace {
        RequestTrace { log: self.clone(), boot, id: Arc::from(id), started: Instant::now() }
    }
}

#[derive(Clone)]
pub struct RequestTrace {
    log: RequestLog,
    boot: u64,
    id: Arc<str>,
    started: Instant,
}

pub(crate) fn micros(start: Instant) -> u64 {
    start.elapsed().as_micros() as u64
}

impl RequestTrace {
    pub fn record(&self, event: &str, data: Value) {
        let mut writer = self.log.0.lock().expect("request log lock");
        if let Some(out) = writer.as_mut() {
            let row = json!({
                "version": 1,
                "event": event,
                "boot": format!("{:016x}", self.boot),
                "request_id": &*self.id,
                "elapsed_us": micros(self.started),
                "data": data,
            });
            let line = format!("{row}\n");
            let Some(left) = out.left.checked_sub(line.len() as u64) else {
                eprintln!("ASTRAL_REQUEST_LOG: the file is full (ASTRAL_REQUEST_LOG_MIB): nothing more is recorded; rotate it and restart");
                *writer = None;
                return;
            };
            out.left = left;
            if let Err(e) = out.file.write_all(line.as_bytes()).and_then(|()| out.file.flush()) {
                eprintln!("ASTRAL_REQUEST_LOG: disabling after write failure: {e}");
                *writer = None;
            }
        }
    }

    pub(crate) fn verify_round(&self, begin: u32, drafts: usize, accepted: usize, us: u64) {
        let committed_end = begin as usize + 1 + accepted;
        self.record(
            "verify_commit",
            json!({
                "begin": begin,
                "target_consumed_end": begin as usize + 1 + drafts,
                "committed_end": committed_end,
                "accepted_drafts": accepted,
                "returned_tokens": accepted + 1,
                "next_anchor_pos": committed_end,
                "graph_launches": 1,
                "graph_round_us": us,
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_log_ends_at_a_whole_line() {
        let path = std::env::temp_dir().join(format!("astral-full-log-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        for _ in 0..2 {
            let t = RequestLog::with_max(&path, 1000).unwrap().request(1, "a");
            (0..50).for_each(|i| t.record("x", json!({ "i": i })));
            assert!(!t.log.recording());
        }
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(text.len() <= 1000 && text.len() > 800, "{}", text.len());
        assert!(text.lines().all(|l| serde_json::from_str::<Value>(l).is_ok()));
    }

    #[test]
    fn synchronized_reject_records_evaluated_committed_and_returned_separately() {
        let key = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("astral-verify-trace-{}-{key}.jsonl", std::process::id()));
        let log = RequestLog::open(&path).unwrap();
        let trace = log.request(3, "chatcmpl-2");
        trace.verify_round(64, 3, 1, 42);
        drop(trace);
        drop(log);
        let line = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let event: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(event["event"], "verify_commit");
        assert_eq!(event["boot"], "0000000000000003");
        assert_eq!(event["request_id"], "chatcmpl-2");
        assert_eq!(
            event["data"],
            json!({
                "begin": 64, "target_consumed_end": 68, "committed_end": 66,
                "accepted_drafts": 1, "returned_tokens": 2, "next_anchor_pos": 66,
                "graph_launches": 1, "graph_round_us": 42,
            })
        );
    }
}
