// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Opt-in JSONL observations from the serving worker. Timings are host intervals.

use serde_json::{json, Value};
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone)]
pub struct RequestLog(Arc<Mutex<Option<BufWriter<File>>>>);

impl RequestLog {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self(Arc::new(Mutex::new(Some(BufWriter::new(file))))))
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
            let result = serde_json::to_writer(&mut *out, &row).and_then(|()| out.write_all(b"\n").and_then(|()| out.flush()).map_err(serde_json::Error::io));
            if let Err(e) = result {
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
