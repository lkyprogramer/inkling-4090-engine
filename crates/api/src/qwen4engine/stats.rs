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

/// Minimum unindexed prompt tokens to offload `Lookup` construction to the background CPU worker.
pub(super) const LOOKUP_BG_THRESHOLD: usize = 4096;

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
    pub(super) vals: Vec<u32>,
    pub(super) used: usize,
    /// The n-grams starting before `built` are in the table.
    built: usize,
}

impl Lookup {
    /// Sizes the initial table from `prompt.len()` plus small output headroom (capped by `limit.max(prompt.len())`)
    /// rather than full context capacity; the table grows dynamically in [`Lookup::insert`] as output grows.
    pub(super) fn new(n: usize, min: usize, cap: usize, prompt: &[u32], limit: usize) -> Lookup {
        Self::from_vec(n, min, cap, prompt.to_vec(), limit)
    }

    pub(super) fn from_vec(n: usize, min: usize, cap: usize, mut prompt: Vec<u32>, limit: usize) -> Lookup {
        let p0 = prompt.len();
        let initial = p0.saturating_add(256).min(limit.max(p0));
        prompt.reserve(initial.saturating_sub(p0));
        let slots = (2usize.saturating_mul(initial)).next_power_of_two().max(1024);
        Lookup { n, min, cap, p0, seq: prompt, keys: vec![0; slots], vals: vec![0; slots], used: 0, built: 0 }
    }

    /// Number of leading tokens in `seq` covered by n-grams already inserted into the table.
    pub(super) fn indexed_len(&self) -> usize {
        if self.built == 0 {
            0
        } else {
            self.built - 1 + self.n
        }
    }

    /// Reuses this table for a new turn's `prompt` when every n-gram already indexed lies within a matching
    /// prefix of `prompt`. When `reused` is `Some(r)` (verified by `PrefixCache::begin` against the same
    /// conversation's chain), skips re-scanning the already-verified prefix in O(1). Returns `None` on
    /// config mismatch, empty index, or rewind/divergence.
    pub(super) fn try_reuse(mut self, prompt: &[u32], reused: Option<usize>, n: usize, min: usize, cap: usize) -> Option<Self> {
        if self.n != n || self.min != min || self.cap != cap || self.built == 0 {
            return None;
        }
        let indexed = self.indexed_len();
        if prompt.len() < indexed {
            return None;
        }
        match reused {
            Some(r) => {
                if r < indexed {
                    return None;
                }
                debug_assert_eq!(self.seq.get(..indexed), prompt.get(..indexed));
            }
            None => {
                if self.seq.get(..indexed) != prompt.get(..indexed) {
                    return None;
                }
            }
        }
        self.seq.truncate(indexed);
        self.seq.extend_from_slice(&prompt[indexed..]);
        self.p0 = prompt.len();
        Some(self)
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

    fn grow(&mut self) {
        let new_len = self.keys.len().checked_mul(2).expect("lookup table size overflow");
        let mask = new_len - 1;
        let mut keys = vec![0u64; new_len];
        let mut vals = vec![0u32; new_len];
        for (&h, &v) in self.keys.iter().zip(&self.vals) {
            if h == 0 {
                continue;
            }
            let mut i = (h as usize) & mask;
            while keys[i] != 0 {
                i = (i + 1) & mask;
            }
            keys[i] = h;
            vals[i] = v;
        }
        self.keys = keys;
        self.vals = vals;
    }

    pub(super) fn insert(&mut self, at: usize) {
        let pos = u32::try_from(at).expect("lookup position exceeds u32::MAX");
        let h = Self::hash(&self.seq[at..at + self.n]);
        let mask = self.keys.len() - 1;
        let mut i = (h as usize) & mask;
        loop {
            if self.keys[i] == h {
                self.vals[i] = pos;
                return;
            }
            if self.keys[i] == 0 {
                if 2 * (self.used + 1) > self.keys.len() {
                    self.grow();
                    let mask = self.keys.len() - 1;
                    let mut j = (h as usize) & mask;
                    while self.keys[j] != 0 {
                        j = (j + 1) & mask;
                    }
                    (self.keys[j], self.vals[j]) = (h, pos);
                    self.used += 1;
                    return;
                }
                (self.keys[i], self.vals[i]) = (h, pos);
                self.used += 1;
                return;
            }
            i = (i + 1) & mask;
        }
    }

    /// Indexes all n-grams currently in `seq` that end strictly before `seq.len()`.
    pub(super) fn build(&mut self) {
        let end = self.seq.len();
        while self.built + self.n < end {
            self.insert(self.built);
            self.built += 1;
        }
    }

    /// Indexes `seq` in chunks while polling `cancel` and `job_cancel`; returns `false` if cancelled.
    pub(super) fn build_cancellable(&mut self, cancel: &std::sync::atomic::AtomicBool, job_cancel: &std::sync::atomic::AtomicBool) -> bool {
        let limit = self.seq.len().saturating_sub(self.n);
        while self.built < limit {
            if cancel.load(Ordering::Relaxed) || job_cancel.load(Ordering::Relaxed) {
                return false;
            }
            let stop = (self.built + 1024).min(limit);
            while self.built < stop {
                self.insert(self.built);
                self.built += 1;
            }
        }
        true
    }

    pub(super) fn find(&self, h: u64) -> Option<usize> {
        let mask = self.keys.len() - 1;
        let mut i = (h as usize) & mask;
        loop {
            match self.keys[i] {
                0 => return None,
                k if k == h => return Some(self.vals[i] as usize),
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
        while self.built + n < end {
            self.insert(self.built);
            self.built += 1;
        }
        let tail = &self.seq[end - n..];
        let at = self.find(Self::hash(tail)).filter(|&p| self.seq[p..p + n] == *tail)?;
        let (from, to) = (at + n, (at + n + self.cap).min(end));
        (to - from >= self.min).then(|| self.seq[from..to].to_vec())
    }
}

enum BuildJob {
    Fresh {
        n: usize,
        min: usize,
        cap: usize,
        prompt: Vec<u32>,
        limit: usize,
        cancel: Arc<std::sync::atomic::AtomicBool>,
        job_cancel: Arc<std::sync::atomic::AtomicBool>,
        tx: std::sync::mpsc::SyncSender<Lookup>,
    },
    Extend {
        lk: Lookup,
        cancel: Arc<std::sync::atomic::AtomicBool>,
        job_cancel: Arc<std::sync::atomic::AtomicBool>,
        tx: std::sync::mpsc::SyncSender<Lookup>,
    },
}

/// Bounded single-worker background CPU builder for long-prompt [`Lookup`] tables.
pub(super) struct LookupBuilder {
    tx: Option<std::sync::mpsc::Sender<BuildJob>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl LookupBuilder {
    pub(super) fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<BuildJob>();
        let worker = std::thread::Builder::new()
            .name("astral-lookup".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        BuildJob::Fresh { n, min, cap, prompt, limit, cancel, job_cancel, tx } => {
                            if cancel.load(Ordering::Relaxed) || job_cancel.load(Ordering::Relaxed) {
                                continue;
                            }
                            let mut lk = Lookup::from_vec(n, min, cap, prompt, limit);
                            if lk.build_cancellable(&cancel, &job_cancel) {
                                let _ = tx.send(lk);
                            }
                        }
                        BuildJob::Extend { mut lk, cancel, job_cancel, tx } => {
                            if lk.build_cancellable(&cancel, &job_cancel) {
                                let _ = tx.send(lk);
                            }
                        }
                    }
                }
            })
            .ok();
        let tx = worker.as_ref().map(|_| tx);
        LookupBuilder { tx, worker }
    }

    pub(super) fn build_fresh(&self, n: usize, min: usize, cap: usize, prompt: Vec<u32>, limit: usize, job_cancel: Arc<std::sync::atomic::AtomicBool>) -> PendingLookup {
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let queued = self.tx.as_ref().is_some_and(|s| s.send(BuildJob::Fresh { n, min, cap, prompt, limit, cancel: cancel.clone(), job_cancel, tx }).is_ok());
        PendingLookup { rx: queued.then_some(rx), cancel }
    }

    pub(super) fn extend(&self, lk: Lookup, job_cancel: Arc<std::sync::atomic::AtomicBool>) -> PendingLookup {
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let queued = self.tx.as_ref().is_some_and(|s| s.send(BuildJob::Extend { lk, cancel: cancel.clone(), job_cancel, tx }).is_ok());
        PendingLookup { rx: queued.then_some(rx), cancel }
    }
}

impl Drop for LookupBuilder {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

/// Handle to an in-flight background [`Lookup`] build; dropping it without [`PendingLookup::wait`] cancels the build.
pub(super) struct PendingLookup {
    rx: Option<std::sync::mpsc::Receiver<Lookup>>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

impl PendingLookup {
    pub(super) fn wait(mut self) -> Option<Lookup> {
        self.rx.take()?.recv().ok()
    }
}

impl Drop for PendingLookup {
    fn drop(&mut self) {
        if self.rx.is_some() {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// Either a ready [`Lookup`] or one being built on the background CPU worker.
pub(super) enum LookupHandle {
    Ready(Lookup),
    Pending(PendingLookup),
}

impl LookupHandle {
    pub(super) fn into_lookup(self) -> Option<Lookup> {
        match self {
            LookupHandle::Ready(lk) => Some(lk),
            LookupHandle::Pending(p) => p.wait(),
        }
    }
}

/// Prepares a [`LookupHandle`] for `prompt`: reuses `cached` when its indexed prefix matches,
/// and offloads indexing to `builder` when more than [`LOOKUP_BG_THRESHOLD`] tokens are unindexed.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_lookup(
    builder: Option<&LookupBuilder>,
    cached: Option<Lookup>,
    reused: Option<usize>,
    n: usize,
    min: usize,
    cap: usize,
    prompt: &[u32],
    limit: usize,
    job_cancel: &Arc<std::sync::atomic::AtomicBool>,
) -> LookupHandle {
    if let Some(mut lk) = cached.and_then(|lk| lk.try_reuse(prompt, reused, n, min, cap)) {
        let unindexed = prompt.len().saturating_sub(lk.indexed_len());
        if unindexed > LOOKUP_BG_THRESHOLD
            && let Some(builder) = builder
        {
            return LookupHandle::Pending(builder.extend(lk, job_cancel.clone()));
        }
        lk.build();
        return LookupHandle::Ready(lk);
    }
    if prompt.len() > LOOKUP_BG_THRESHOLD
        && let Some(builder) = builder
    {
        return LookupHandle::Pending(builder.build_fresh(n, min, cap, prompt.to_vec(), limit, job_cancel.clone()));
    }
    let mut lk = Lookup::new(n, min, cap, prompt, limit);
    lk.build();
    LookupHandle::Ready(lk)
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
