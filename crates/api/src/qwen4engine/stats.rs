// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! What a request reports when it ends.

use super::*;

/// What a request did, for its receipt.
#[derive(Default)]
pub(super) struct Stats {
    pub(super) mode: &'static str,
    pub(super) prefill_ms: f64,
    pub(super) decode_ms: f64,
    pub(super) rounds: usize,
    pub(super) accepted: usize,
    pub(super) emitted: usize,
    /// The tokens sent, for the receipt (G3 compares them with the CLI).
    pub(super) tokens: Vec<u32>,
    /// Q4-18: the prefix path ("continue", "rewind", "cold"; empty without reuse) and the prompt tokens it skipped.
    pub(super) reuse: &'static str,
    pub(super) reused: usize,
    /// Q4-21 (ASTRAL_Q4_REUSE_CK): the host checkpoints held after the request and their bytes.
    pub(super) marks: (usize, usize),
    /// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): sampled rows read whole (no span held between top_k and the device's candidate cap).
    pub(super) sample_full_rows: usize,
    /// Q4-21 (P-E): when the worker took the job; the prefix lookup (a rewind's restore included) and the first token sent, in ms
    /// from then.
    pub(super) t_start: Option<Instant>,
    pub(super) begin_ms: f64,
    pub(super) first_ms: f64,
    /// Q4-23 (ASTRAL_Q4_PARK): what the request's switch did, its time, and the parked conversations and their bytes after it.
    pub(super) park: &'static str,
    pub(super) park_ms: f64,
    /// KV-1: the time to map the prompt's rows (demotions for them included).
    pub(super) grow_ms: f64,
    pub(super) lanes: (usize, usize),
    /// Q4-24 (ASTRAL_Q4_HOST_PARK): host-parked conversations, host bytes in use and taken after the switch; lanes it moved to the host
    /// and dropped.
    pub(super) host: (usize, usize, usize),
    pub(super) moves: (usize, usize),
    /// Q4-24: the switch's demotion and host restore milliseconds ([`Park::split_ms`]).
    pub(super) split_ms: (f64, f64),
    /// Q4-24 diagnostics: the request's host table reads (calls, total ms, longest ms) and the bytes the process read from storage
    /// during it (`read_bytes` of /proc/self/io; None where unreadable).
    pub(super) host_rows: (u64, f64, f64),
    pub(super) io_read: Option<u64>,
    /// v3.0.453 (ASTRAL_REQUEST_LOG_ROUNDS): the request's speculative rounds; None when the log does not record them.
    pub(super) round_log: Option<Vec<RoundRec>>,
    /// v3.0.455 (ASTRAL_Q4_LOOKUP): the rounds whose drafts came from the prompt lookup, and how many of those the target accepted.
    pub(super) lookups: usize,
    pub(super) lookup_accepted: usize,
    /// Q4-26 (ASTRAL_Q4_PREFIX_POOL): what the prefill did at the prompt's anchor ("stored", "split" when the pool held it or had no
    /// room; empty when it started past it), the store's ms, and the shared prefixes after the request.
    pub(super) pool: &'static str,
    pub(super) pool_ms: f64,
    pub(super) pool_n: usize,
    /// v3.0.465 (thinking budget): the model's tokens it may still send in the open reasoning (None once closed, or without a
    /// budget), those it sent there, and whether the budget closed it.
    pub(super) think_left: Option<usize>,
    pub(super) think_tokens: usize,
    pub(super) think_forced: bool,
    /// The tokens sent of a call's start while its name is open; the rest of the only name it fits, to be sent next
    /// ([`crate::engine::ToolNames`]); and how many names were completed so.
    pub(super) name_at: Option<usize>,
    pub(super) name_rest: Vec<u32>,
    pub(super) names_completed: usize,
    /// KV-2: the most requests running beside it (itself included), its own prefill and decode milliseconds, its turns, and how often
    /// and how long (ms) it waited on the host for room.
    pub(super) sessions: usize,
    pub(super) own_ms: (f64, f64),
    /// Full merged time experienced by this member, and its row-weighted share of that time.
    pub(super) merged_ms: f64,
    pub(super) merged_part_ms: f64,
    pub(super) turns: usize,
    pub(super) suspends: (usize, f64),
    /// KV-2: decode rounds and their milliseconds while a state was on its way to or from the host, and otherwise; and the longest time
    /// (ms) between two turns.
    pub(super) moving: [(usize, f64); 2],
    pub(super) now_moving: bool,
    pub(super) between_ms: f64,
    /// KV-3: its rounds in merged verifies, those verifies' conversations with rows and rows in all, and its drafts left out for room.
    pub(super) merged: (usize, usize, usize, usize),
    /// KV-3: how often its drafts were right in the last merged rounds.
    pub(super) right: Option<f32>,
}

/// v3.0.453: one speculative round for the lab request log: the committed position before it, the drafts, how many of them the
/// target accepted and how many the session kept, and the host time of the propose and of the verify, emit and commit (µs).
/// v3.0.455: and whether the drafts came from the prompt lookup (the propose time is then the lookup's).
pub(super) struct RoundRec {
    pub(super) c0: u64,
    pub(super) drafts: Vec<u32>,
    pub(super) acc: usize,
    pub(super) kept: usize,
    propose_us: u64,
    verify_us: u64,
    pub(super) lookup: bool,
    /// KV-2: a state was on its way to or from the host.
    pub(super) moving: bool,
}

/// The request log's `round_log`: one `[c0, drafts, accepted, kept, propose_us, verify_us, lookup (0/1)]` array per round (KV-2: and a
/// 1 more when a state was on its way to or from the host).
pub(super) fn round_log_json(log: &[RoundRec]) -> serde_json::Value {
    let one = |r: &RoundRec| {
        let mut v = vec![json!(r.c0), json!(r.drafts), json!(r.acc), json!(r.kept), json!(r.propose_us), json!(r.verify_us), json!(u8::from(r.lookup))];
        if r.moving {
            v.push(json!(1));
        }
        serde_json::Value::Array(v)
    };
    serde_json::Value::Array(log.iter().map(one).collect())
}

/// Counts a round's lookup drafts and, when the lab request log records rounds, times the round (no clock read otherwise).
#[allow(clippy::too_many_arguments)]
pub(super) fn log_round(st: &mut Stats, c0: u64, drafts: Vec<u32>, acc: usize, kept: usize, lookup: bool, tp: Option<Instant>, tv: Option<Instant>) {
    if lookup {
        st.lookups += 1;
        st.lookup_accepted += acc;
    }
    let moving = st.now_moving;
    if let (Some(rl), Some(tp), Some(tv)) = (st.round_log.as_mut(), tp, tv) {
        let us = |d: std::time::Duration| u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
        rl.push(RoundRec { c0, drafts, acc, kept, propose_us: us(tv - tp), verify_us: us(tv.elapsed()), lookup, moving });
    }
}

/// The shortest prompt whose [`Lookup`] is made ahead.
pub(super) const LOOKUP_AHEAD: usize = 4096;

/// v3.0.455 P0 (ASTRAL_Q4_LOOKUP): prompt lookup. At a round's anchor (the last token of the prompt and the tokens sent), the
/// most recent earlier occurrence of the last `n` tokens proposes the tokens that followed it, at most `cap` (the draft's block
/// less one: the rows one verify takes) and none when fewer than `min`. The round verifies them in place of the draft's proposal;
/// the draft's context still takes every committed token (`Session::commit`), and a proposal is a one-point draft like the
/// draft's, so greedy and sampled rounds keep the target's output. The n-grams sit in an open-addressing table (latest
/// position per n-gram hash, a hit checked against the tokens), filled as the anchor moves.
pub(super) struct Lookup {
    pub(super) n: usize,
    pub(super) min: usize,
    pub(super) cap: usize,
    /// The prompt's length; `seq` holds the prompt and the tokens sent so far.
    p0: usize,
    pub(super) seq: Vec<u32>,
    /// n-gram hashes (0: an empty slot) and their latest start; at most half the slots are used.
    pub(super) keys: Vec<u64>,
    vals: Vec<usize>,
    pub(super) used: usize,
    /// The n-grams starting before `built` are in the table.
    built: usize,
}

impl Lookup {
    /// `limit`: the most tokens the request's prompt and output can hold (the table takes twice as many slots).
    pub(super) fn new(n: usize, min: usize, cap: usize, prompt: &[u32], limit: usize) -> Lookup {
        let slots = (2 * limit.max(prompt.len())).next_power_of_two().max(1024);
        Lookup { n, min, cap, p0: prompt.len(), seq: prompt.to_vec(), keys: vec![0; slots], vals: vec![0; slots], used: 0, built: 0 }
    }

    /// [`Lookup::new`] with the prompt's n-grams in it, made on a thread of its own while the prompt is prefilled: some ms for a long
    /// one, which the engine would spend between the first token and the first round, every conversation waiting. None for a short
    /// prompt, whose table the first proposal fills.
    pub(super) fn ahead(n: usize, min: usize, cap: usize, prompt: &[u32], limit: usize) -> Option<std::thread::JoinHandle<Lookup>> {
        if prompt.len() < LOOKUP_AHEAD {
            return None;
        }
        let prompt = prompt.to_vec();
        let make = move || {
            let mut l = Lookup::new(n, min, cap, &prompt, limit);
            l.fill();
            l
        };
        std::thread::Builder::new().name("astral-lookup".into()).spawn(make).ok()
    }

    /// Puts in the n-grams that end before the last token.
    fn fill(&mut self) {
        while self.built + self.n < self.seq.len() {
            self.insert(self.built);
            self.built += 1;
        }
    }

    fn hash(g: &[u32]) -> u64 {
        let mut h = 0x243F_6A88_85A3_08D3u64;
        for &t in g {
            h = (h ^ u64::from(t)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        }
        h ^= h >> 32;
        h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        (h ^ (h >> 32)) | 1
    }

    pub(super) fn insert(&mut self, at: usize) {
        let h = Self::hash(&self.seq[at..at + self.n]);
        let mask = self.keys.len() - 1;
        let mut i = (h as usize) & mask;
        loop {
            if self.keys[i] == h {
                self.vals[i] = at;
                return;
            }
            if self.keys[i] == 0 {
                // Past half the slots, new n-grams are left out (a probe always meets an empty slot).
                if 2 * (self.used + 1) <= self.keys.len() {
                    (self.keys[i], self.vals[i]) = (h, at);
                    self.used += 1;
                }
                return;
            }
            i = (i + 1) & mask;
        }
    }

    pub(super) fn find(&self, h: u64) -> Option<usize> {
        let mask = self.keys.len() - 1;
        let mut i = (h as usize) & mask;
        loop {
            match self.keys[i] {
                0 => return None,
                k if k == h => return Some(self.vals[i]),
                _ => i = (i + 1) & mask,
            }
        }
    }

    /// The proposal at the anchor, `out` being every token sent (its last one the anchor).
    pub(super) fn propose(&mut self, out: &[u32]) -> Option<Vec<u32>> {
        if let Some(new) = out.get(self.seq.len() - self.p0..) {
            self.seq.extend_from_slice(new);
        }
        let (n, end) = (self.n, self.seq.len());
        if end <= n {
            return None;
        }
        // The occurrences that end before the anchor.
        self.fill();
        let tail = &self.seq[end - n..];
        let at = self.find(Self::hash(tail)).filter(|&p| self.seq[p..p + n] == *tail)?;
        let (from, to) = (at + n, (at + n + self.cap).min(end));
        (to - from >= self.min).then(|| self.seq[from..to].to_vec())
    }
}

/// Q4-24 diagnostics: `read_bytes` of /proc/self/io (what the process has read from storage, page cache hits not counted).
pub(super) fn io_read_bytes() -> Option<u64> {
    let t = std::fs::read_to_string("/proc/self/io").ok()?;
    t.lines().find_map(|l| l.strip_prefix("read_bytes:"))?.trim().parse().ok()
}

/// Q4-24: after a request (its answer sent): host copies of the newly device-parked states, then the host tier's upkeep. Q4-25: and
/// the conversations now held, for the waiting jobs' costs.
pub(super) fn after_job(b: &mut Backend, rx: &JobReceiver) {
    if let Some(p) = b.park.as_mut() {
        p.upkeep(false);
        if let Err(e) = p.write_behind(&b.s) {
            eprintln!("astral: host copy of parked conversations failed ({e})");
        }
        p.upkeep(false);
        p.tidy();
    }
    rx.publish(b.known());
}
