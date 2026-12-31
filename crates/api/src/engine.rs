// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The engine thread: owns the GPU session (and the DSpark draft), runs one request at a
//! time from a bounded queue and streams tokens back over a per-request channel. A dropped
//! receiver cancels its request at the next token or round.

use astral_core::{AstralError, Result};
use astral_model::inkling::{Session, Weights};
use astral_model::request_log::{RequestLog, RequestTrace};
use serde_json::json;
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    pub gguf: PathBuf,
    /// Native checkpoint directory with `mtp.safetensors` (the DSpark draft); None: no draft.
    pub draft: Option<PathBuf>,
    /// A second draft directory and the context length (prompt tokens) from which it is used.
    pub draft_alt: Option<(PathBuf, usize)>,
    /// Drafted tokens verified per round.
    pub k: usize,
    /// Context capacity (positions) of the session.
    pub ctx: u32,
    /// Requests waiting beyond the running one.
    pub queue: usize,
}

pub enum Event {
    Token(u32),
    /// The request finished: "stop" (a stop token) or "length". `cached`: the prompt tokens taken from the kept prefix instead
    /// of computed (reported as `usage.prompt_tokens_details.cached_tokens`; 0 without prefix reuse).
    Done {
        finish: &'static str,
        cached: usize,
    },
    Error(String),
}

/// Q4-25: the scheduling class of a request (`ASTRAL_SCHED=1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Class {
    /// A client waits on it (the default).
    #[default]
    Interactive,
    /// A sub-agent's request: runs after the interactive ones, and as one of them once it waited [`PROMOTE`].
    Background,
}

impl Class {
    /// From the request headers: `x-astral-priority: interactive | background` first; then Codex's `x-openai-subagent`
    /// (`thread_spawn`, a spawned agent, `collab_spawn` in older versions, `review`, `memory_consolidation`: background;
    /// `compact`, which the user waits on, and other values: interactive); neither: interactive.
    pub fn from_headers(priority: Option<&str>, subagent: Option<&str>) -> Self {
        match priority.map(|p| p.trim().to_ascii_lowercase()).as_deref() {
            Some("background") => return Self::Background,
            Some("interactive") => return Self::Interactive,
            _ => {}
        }
        match subagent.map(str::trim) {
            Some("thread_spawn" | "collab_spawn" | "review" | "memory_consolidation") => Self::Background,
            _ => Self::Interactive,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Interactive => "interactive",
            Self::Background => "background",
        }
    }
}

/// Q4-25: tokens per prefix mark. A waiting job's cost is its prompt less the longest marked prefix a recent conversation
/// shares with it ([`JobReceiver::publish`]).
pub const MARK: usize = 1024;

/// Q4-25: the running FNV-1a hash of `tokens` at each multiple of [`MARK`] tokens, apart for each [`Job::salt`].
pub fn prefix_marks(tokens: &[u32], salt: u64) -> Vec<u64> {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut out = Vec::with_capacity(tokens.len() / MARK);
    for (i, &t) in tokens.iter().enumerate() {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        if (i + 1) % MARK == 0 {
            out.push(h ^ salt);
        }
    }
    out
}

/// Q4-25: a background job that waited this long runs as an interactive one (the cross-class cap).
const PROMOTE: Duration = Duration::from_secs(60);
/// Q4-25: within a class, a job that waited this long goes first (the longest waiting of them).
const FORCE: Duration = Duration::from_secs(30);
/// Q4-25: tokens of cost each second of waiting takes off.
const AGING: f64 = 4096.0;
/// Q4-25: a job gives way at most this many times.
const MAX_YIELDS: u32 = 2;
/// Q4-25: a job of the same class takes the running one's place only when its cost times this is under the running one's
/// tokens left, and at least [`YIELD_MIN`] are left.
const YIELD_RATIO: usize = 4;
const YIELD_MIN: usize = 8192;

/// Q4-25: what the scheduler sees of a job.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Waiting {
    pub class: Class,
    /// Prompt tokens to compute.
    pub cost: usize,
    pub waited: Duration,
}

impl Waiting {
    fn class(&self) -> Class {
        if self.class == Class::Background && self.waited >= PROMOTE {
            Class::Interactive
        } else {
            self.class
        }
    }

    fn score(&self) -> f64 {
        self.cost as f64 - AGING * self.waited.as_secs_f64()
    }
}

/// Q4-25: which of the waiting jobs runs next: the best class (background ones that waited [`PROMOTE`] count as
/// interactive); in it, the longest waiting of those that waited [`FORCE`], else the lowest cost less [`AGING`] per second
/// waited (ties: the longest waiting). None when none waits.
pub(crate) fn pick(w: &[Waiting]) -> Option<usize> {
    let best = w.iter().map(Waiting::class).min()?;
    let cands = || w.iter().enumerate().filter(move |(_, x)| x.class() == best);
    if let Some((i, _)) = cands().filter(|(_, x)| x.waited >= FORCE).max_by_key(|(_, x)| x.waited) {
        return Some(i);
    }
    cands().min_by(|(_, a), (_, b)| a.score().total_cmp(&b.score()).then(b.waited.cmp(&a.waited))).map(|(i, _)| i)
}

/// Total order matching [`pick`]: best class first, then `FORCE` jobs by longest wait (ties: later index, matching `max_by_key`),
/// then lowest aged score, then longest wait, then earlier index (matching `min_by`).
fn cmp_waiting(ia: usize, a: &Waiting, ib: usize, b: &Waiting) -> std::cmp::Ordering {
    a.class().cmp(&b.class()).then_with(|| match (a.waited >= FORCE, b.waited >= FORCE) {
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        (true, true) => b.waited.cmp(&a.waited).then(ib.cmp(&ia)),
        (false, false) => a.score().total_cmp(&b.score()).then(b.waited.cmp(&a.waited)).then(ia.cmp(&ib)),
    })
}

/// Q4-25: whether the running job `cur` (`left` prompt tokens still to prefill, given way `yields` times) gives way to one of
/// `w`: one of a better class, or of the same class costing under 1/[`YIELD_RATIO`] of `left` (not when `cur` waited
/// [`FORCE`] itself, nor with fewer than [`YIELD_MIN`] left); at most [`MAX_YIELDS`] times.
pub(crate) fn yields_to(cur: &Waiting, left: usize, yields: u32, w: &[Waiting]) -> bool {
    if yields >= MAX_YIELDS {
        return false;
    }
    let c = cur.class();
    w.iter().any(|x| x.class() < c || (x.class() == c && cur.waited < FORCE && left >= YIELD_MIN && x.cost.saturating_mul(YIELD_RATIO) < left))
}

/// v3.0.465: a request's thinking budget: at most `budget` tokens of the model while the reasoning its prompt opened is not closed
/// by `close` or `tool_open`; then `end` (the closing text, `close` in it) is sent and computed in the model's place, and the answer follows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkBudget {
    pub budget: usize,
    pub close: u32,
    pub tool_open: u32,
    pub end: Vec<u32>,
}

/// The names a call of the model can have, as tokens: `names` holds the start of a call's text for each tool the request offers
/// ("\n<function=NAME>\n" after `tool_open`). When the model ends a name that is none of them but the start of exactly one ("exec" for
/// "exec_command"), the call would be refused: the rest of that name is sent and computed in the ending's place. A name that differs
/// in any other way is left as it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolNames {
    pub tool_open: u32,
    /// The start with an empty name, which is not completed.
    pub empty: Vec<u32>,
    /// The tokens that end a name.
    pub ends: Vec<u32>,
    pub names: Vec<Vec<u32>>,
}

/// What a token does to a call's start.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum NameStep<'a> {
    /// It goes on with a name.
    On,
    /// It ends the name, or no single name is left to go on with.
    Over,
    /// It ends the name early, and only one name starts so: the rest of that name.
    Rest(&'a [u32]),
}

impl ToolNames {
    pub(crate) fn step(&self, start: &[u32], t: u32) -> NameStep<'_> {
        let mut fits = self.names.iter().filter(|n| n.len() > start.len() && n.starts_with(start));
        if let Some(n) = fits.clone().find(|n| n[start.len()] == t) {
            return if n.len() == start.len() + 1 { NameStep::Over } else { NameStep::On };
        }
        match (fits.next(), fits.next()) {
            (Some(n), None) if self.ends.contains(&t) && start.len() >= self.empty.len() && start != self.empty => NameStep::Rest(&n[start.len()..]),
            _ => NameStep::Over,
        }
    }
}

/// Readiness state of the engine worker and its request queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Readiness {
    Ready,
    QueueFull,
    Draining,
    Stopped,
}

/// Typed failure returned by [`Engine::submit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    QueueFull,
    Draining,
    Stopped,
}

impl SubmitError {
    pub fn message(self) -> &'static str {
        match self {
            Self::QueueFull => "server busy: request queue is full",
            Self::Draining => "engine draining",
            Self::Stopped => "engine unavailable: worker stopped",
        }
    }
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

/// Drop guard tracking a job currently dispatched to the engine worker.
pub(crate) struct ActiveJob(Arc<AtomicUsize>);

impl ActiveJob {
    fn new(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter.clone())
    }
}

impl Drop for ActiveJob {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct Job {
    pub prompt: Arc<[u32]>,
    pub max_tokens: usize,
    pub stop_ids: Vec<u32>,
    pub use_draft: bool,
    /// `(temperature, top_p, seed)`; None: greedy.
    pub sampling: Option<(f32, f32, u64)>,
    /// Q4-21 (audit F4): the request's top_k (0: off), before top_p; the Qwen4 engine applies it.
    pub top_k: u32,
    /// Set when the client is gone: the job is dropped before its prefill, or at the next token.
    pub cancel: Arc<AtomicBool>,
    /// Set when the answer reached a stop string: the job ends at the next token as at a stop token (it is not cancelled: the
    /// engine keeps the conversation and sends [`Event::Done`]).
    pub halt: Arc<AtomicBool>,
    pub tx: Sender<Event>,
    pub trace: Option<RequestTrace>,
    /// Only states kept from jobs of the same salt are reused for it: how long its prefill takes tells nothing of the others' prompts.
    pub salt: u64,
    /// Q4-25: its class, its prompt's [`prefix_marks`], when it was queued and how often it gave way.
    pub class: Class,
    pub marks: Vec<u64>,
    pub queued: Instant,
    pub yields: u32,
    /// Q4-26: where the prompt's leading system turns end (ascending; none when not known): ends of prefixes shared across
    /// conversations.
    pub anchors: Vec<usize>,
    /// v3.0.465: the thinking budget (Qwen4).
    pub think: Option<ThinkBudget>,
    /// The names a tool call can have (Qwen4, a request with tools).
    pub names: Option<ToolNames>,
    /// Monotonic queue ID assigned in [`JobQueue::submit`] for lock-free admission claim.
    pub(crate) id: u64,
    /// Tracks this job while it is dispatched to the engine worker.
    pub(crate) active: Option<ActiveJob>,
}

/// Lightweight descriptor snapshotted under [`JobQueue::pending`] so admission can evaluate fit outside the mutex.
#[derive(Clone, Debug)]
pub(crate) struct JobCandidate {
    pub id: u64,
    pub class: Class,
    pub salt: u64,
    pub prompt: Arc<[u32]>,
}

impl JobCandidate {
    pub(crate) fn from_job(job: &Job) -> Self {
        Self { id: job.id, class: job.class, salt: job.salt, prompt: Arc::clone(&job.prompt) }
    }
}

impl Job {
    /// Q4-25: the scheduling fields of a new job of `class` with `prompt` and `salt`.
    pub fn sched(class: Class, prompt: &[u32], salt: u64) -> (Class, Vec<u64>, Instant, u32) {
        (class, prefix_marks(prompt, salt), Instant::now(), 0)
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(prompt: Vec<u32>) -> Self {
        let (class, marks, queued, yields) = Self::sched(Class::Interactive, &prompt, 0);
        Job {
            salt: 0,
            prompt: Arc::from(prompt),
            max_tokens: 1,
            stop_ids: vec![],
            use_draft: false,
            sampling: None,
            top_k: 0,
            cancel: Arc::new(AtomicBool::new(false)),
            halt: Arc::default(),
            tx: mpsc::channel().0,
            trace: None,
            class,
            marks,
            queued,
            yields,
            anchors: Vec::new(),
            think: None,
            names: None,
            id: 0,
            active: None,
        }
    }

    /// Q4-25: the prompt tokens to compute, the longest marked prefix of a `known` conversation taken off.
    fn cost(&self, known: &HashSet<u64>) -> usize {
        let shared = self.marks.iter().rposition(|h| known.contains(h)).map_or(0, |i| (i + 1) * MARK);
        self.prompt.len().saturating_sub(shared)
    }

    fn waiting(&self, known: &HashSet<u64>, now: Instant) -> Waiting {
        Waiting { class: self.class, cost: self.cost(known), waited: now.saturating_duration_since(self.queued) }
    }

    pub(crate) fn cancelled_in_queue(&self) -> bool {
        let cancelled = self.cancel.load(Ordering::Relaxed);
        if cancelled && let Some(trace) = &self.trace {
            trace.record(
                "request_end",
                json!({
                    "phase": "queue", "finish": "cancelled",
                    "committed_end": 0, "worker_enqueued_tokens": 0,
                }),
            );
        }
        cancelled
    }
}

/// Only a local operator can create the marker. The cancellation flag stays
/// alive for the entire worker job, including when the HTTP client is gone.
/// A handler still writing the answer can keep it alive a little longer.
struct Drain {
    marker: PathBuf,
}

impl Drain {
    fn requested(&self) -> std::io::Result<bool> {
        match self.marker.symlink_metadata() {
            Ok(m) if m.is_file() => Ok(true),
            Ok(_) => Err(std::io::Error::other("expected a regular drain marker")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }
}

#[derive(Default)]
struct Pending {
    drain: Option<Drain>,
    /// Set by the first shutdown signal (`SIGINT`/`SIGTERM`) even when `ASTRAL_DRAIN_FILE` is unset.
    signal_drain: bool,
    /// Weak cancellation handles of jobs currently dispatched to the worker or handler.
    dispatched: Vec<std::sync::Weak<AtomicBool>>,
    jobs: VecDeque<Job>,
    next_id: u64,
    closed: bool,
    /// Q4-25 (`ASTRAL_SCHED=1`): jobs are picked by [`pick`] (else in order) and may give way ([`JobReceiver::should_yield`]).
    sched: bool,
    /// Q4-25: the prefix marks of the recent conversations ([`JobReceiver::publish`]).
    known: HashSet<u64>,
}

impl Pending {
    fn draining(&self) -> bool {
        self.signal_drain || self.drain.as_ref().is_some_and(|d| d.requested().unwrap_or(true))
    }

    // Probes must not emit request_end or remove entries. Submission reaps them
    // once it actually needs the space, preserving the order of live jobs.
    fn has_room(&self, capacity: usize) -> bool {
        self.jobs.len() < capacity || self.jobs.iter().filter(|j| !j.cancel.load(Ordering::Relaxed)).nth(capacity - 1).is_none()
    }

    fn ordered_indices(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.jobs.len()).collect();
        if self.sched && order.len() > 1 {
            let now = Instant::now();
            let w: Vec<Waiting> = self.jobs.iter().map(|j| j.waiting(&self.known, now)).collect();
            order.sort_by(|&a, &b| cmp_waiting(a, &w[a], b, &w[b]));
        }
        order
    }

    fn dispatch(&mut self, pos: usize, running: &Arc<AtomicUsize>) -> Option<Job> {
        let mut job = self.jobs.remove(pos)?;
        job.active = Some(ActiveJob::new(running));
        self.dispatched.retain(|weak| weak.strong_count() != 0);
        self.dispatched.push(Arc::downgrade(&job.cancel));
        Some(job)
    }

    /// The next job to run: the first, or with `sched` the one [`pick`] chooses; cancelled ones are dropped.
    fn take(&mut self, running: &Arc<AtomicUsize>) -> Option<Job> {
        self.take_if(|_| true, running)
    }

    /// [`Pending::take`] among the jobs `ok` allows, short-circuiting on the first match in FIFO or [`pick`] order.
    fn take_if(&mut self, mut ok: impl FnMut(&Job) -> bool, running: &Arc<AtomicUsize>) -> Option<Job> {
        self.jobs.retain(|j| !j.cancelled_in_queue());
        let pos = if self.sched { self.ordered_indices().into_iter().find(|&i| ok(&self.jobs[i]))? } else { self.jobs.iter().position(ok)? };
        self.dispatch(pos, running)
    }

    /// Phase 1 of lock-free admission: reap cancelled jobs and snapshot ordered descriptors.
    fn snapshot(&mut self) -> Vec<JobCandidate> {
        self.jobs.retain(|j| !j.cancelled_in_queue());
        if self.jobs.is_empty() {
            return Vec::new();
        }
        if self.sched {
            self.ordered_indices().into_iter().map(|i| JobCandidate::from_job(&self.jobs[i])).collect()
        } else {
            self.jobs.iter().map(JobCandidate::from_job).collect()
        }
    }

    /// Phase 3 of lock-free admission: claim `id` if still queued and uncancelled.
    fn claim(&mut self, id: u64, running: &Arc<AtomicUsize>) -> Option<Job> {
        if self.closed {
            return None;
        }
        let pos = self.jobs.iter().position(|j| j.id == id)?;
        if self.jobs[pos].cancelled_in_queue() {
            self.jobs.remove(pos);
            return None;
        }
        self.dispatch(pos, running)
    }
}

struct JobQueue {
    capacity: usize,
    pending: Mutex<Pending>,
    ready: Condvar,
    running: Arc<AtomicUsize>,
}

pub(super) struct JobReceiver(Arc<JobQueue>);

impl JobQueue {
    fn bounded(capacity: usize) -> (Arc<Self>, JobReceiver) {
        let sched = astral_core::settings::var_os("ASTRAL_SCHED").is_some_and(|v| v == "1");
        let pending = Mutex::new(Pending { sched, ..Pending::default() });
        let queue = Arc::new(Self { capacity: capacity.max(1), pending, ready: Condvar::new(), running: Arc::new(AtomicUsize::new(0)) });
        (queue.clone(), JobReceiver(queue))
    }

    fn submit(&self, mut job: Job) -> std::result::Result<(), SubmitError> {
        let mut p = self.pending.lock().unwrap();
        if p.closed {
            return Err(SubmitError::Stopped);
        }
        if p.draining() {
            return Err(SubmitError::Draining);
        }
        // A job that gave way comes back whatever the length ([`JobReceiver::requeue`]), so it can be past the capacity.
        if p.jobs.len() >= self.capacity {
            p.jobs.retain(|j| !j.cancelled_in_queue());
            if !p.has_room(self.capacity) {
                return Err(SubmitError::QueueFull);
            }
        }
        p.next_id += 1;
        job.id = p.next_id;
        if let Some(trace) = &job.trace {
            trace.record(
                "request_queued",
                json!({
                    "mode": if job.use_draft { "spec" } else { "plain" },
                    "prompt_tokens": job.prompt.len(), "max_tokens": job.max_tokens, "class": job.class.name(),
                }),
            );
        }
        p.jobs.push_back(job);
        self.ready.notify_one();
        Ok(())
    }
}

impl JobReceiver {
    pub(super) fn recv(&self) -> std::result::Result<Job, mpsc::RecvError> {
        let mut p = self.0.pending.lock().unwrap();
        loop {
            if let Some(job) = p.take(&self.0.running) {
                return Ok(job);
            } else if p.closed {
                return Err(mpsc::RecvError);
            } else {
                p = self.0.ready.wait(p).unwrap();
            }
        }
    }

    /// KV-2: the next job among those `ok` allows, if one waits now.
    #[cfg(test)]
    pub(super) fn try_recv(&self, ok: impl FnMut(&Job) -> bool) -> Option<Job> {
        self.0.pending.lock().unwrap().take_if(ok, &self.0.running)
    }

    /// Two-phase admission: snapshots ordered candidates under [`JobQueue::pending`], evaluates `ok` outside the lock,
    /// and re-locks to claim the first fitting live candidate by ID.
    pub(super) fn try_recv_admit(&self, mut ok: impl FnMut(&JobCandidate) -> bool) -> Option<Job> {
        let cands = self.0.pending.lock().unwrap().snapshot();
        for cand in &cands {
            if !ok(cand) {
                continue;
            }
            if let Some(job) = self.0.pending.lock().unwrap().claim(cand.id, &self.0.running) {
                return Some(job);
            }
        }
        None
    }

    /// Q4-25: the prefix marks of the recent conversations, for the waiting jobs' costs.
    pub(super) fn publish(&self, known: HashSet<u64>) {
        self.0.pending.lock().unwrap().known = known;
    }

    /// Q4-25: whether the running `job`, `left` prompt tokens still to prefill, gives way to a waiting one ([`yields_to`]);
    /// false without `ASTRAL_SCHED=1`.
    pub(super) fn should_yield(&self, job: &Job, left: usize) -> bool {
        let p = self.0.pending.lock().unwrap();
        if !p.sched || p.jobs.is_empty() {
            return false;
        }
        let now = Instant::now();
        let w: Vec<Waiting> = p.jobs.iter().filter(|j| !j.cancel.load(Ordering::Relaxed)).map(|j| j.waiting(&p.known, now)).collect();
        yields_to(&job.waiting(&p.known, now), left, job.yields, &w)
    }

    /// Q4-25: a job that gave way goes back to the queue (ahead of the others, its queued time kept).
    pub(super) fn requeue(&self, mut job: Job) {
        job.yields += 1;
        self.put_back(job);
    }

    /// A capacity estimate proved optimistic. The job has not run or yielded.
    pub(super) fn put_back(&self, mut job: Job) {
        job.active = None;
        let mut p = self.0.pending.lock().unwrap();
        if !p.closed {
            let flag = Arc::downgrade(&job.cancel);
            if let Some(i) = p.dispatched.iter().position(|w| w.ptr_eq(&flag)) {
                p.dispatched.swap_remove(i);
            }
            p.jobs.push_front(job);
            self.0.ready.notify_one();
        }
    }

    /// Q4-24: [`JobReceiver::recv`] waiting at most `d`: Ok(None) when no job came by then.
    pub(super) fn recv_timeout(&self, d: Duration) -> std::result::Result<Option<Job>, mpsc::RecvError> {
        let deadline = Instant::now() + d;
        let mut p = self.0.pending.lock().unwrap();
        loop {
            if let Some(job) = p.take(&self.0.running) {
                return Ok(Some(job));
            } else if p.closed {
                return Err(mpsc::RecvError);
            } else {
                let now = Instant::now();
                if now >= deadline {
                    return Ok(None);
                }
                p = self.0.ready.wait_timeout(p, deadline - now).unwrap().0;
            }
        }
    }
}

impl Drop for JobReceiver {
    fn drop(&mut self) {
        let mut p = self.0.pending.lock().unwrap();
        p.closed = true;
        p.jobs.clear();
    }
}

struct WorkerHandle {
    handle: std::thread::JoinHandle<()>,
    done: Arc<(Mutex<bool>, Condvar)>,
}

struct NotifyDone(Arc<(Mutex<bool>, Condvar)>);

impl Drop for NotifyDone {
    fn drop(&mut self) {
        if let Ok(mut done) = self.0 .0.lock() {
            *done = true;
            self.0 .1.notify_all();
        }
    }
}

pub struct Engine {
    tx: Arc<JobQueue>,
    pub capacity: u32,
    pub draft: bool,
    pub k: usize,
    request_log: Option<RequestLog>,
    worker: Mutex<Option<WorkerHandle>>,
    shutdown_timeout: Duration,
    shutdown_deadline: Mutex<Option<Instant>>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let deadline = self.shutdown_deadline.lock().ok().and_then(|d| *d).unwrap_or_else(|| Instant::now() + self.shutdown_timeout);
        self.shutdown(deadline);
    }
}

impl Engine {
    #[cfg(test)]
    pub(super) fn test_engine() -> (Arc<Self>, JobReceiver) {
        Self::test_engine_with_capacity(1)
    }

    #[cfg(test)]
    pub(super) fn test_engine_with_capacity(capacity: usize) -> (Arc<Self>, JobReceiver) {
        let (tx, rx) = JobQueue::bounded(capacity);
        (
            Arc::new(Self {
                tx,
                capacity: 8192,
                draft: false,
                k: 0,
                request_log: None,
                worker: Mutex::new(None),
                shutdown_timeout: crate::DEFAULT_SHUTDOWN_TIMEOUT,
                shutdown_deadline: Mutex::new(None),
            }),
            rx,
        )
    }

    /// Loads the model on a new engine thread and returns once it is ready to serve.
    pub fn start(cfg: EngineConfig) -> Result<Arc<Engine>> {
        let queue = cfg.queue;
        Self::start_with(
            queue,
            move || {
                let s = load(&cfg)?;
                let (capacity, draft) = (s.capacity(), s.spec_enabled());
                Ok((s, capacity, draft, cfg.k))
            },
            |mut s, rx| run(&mut s, rx),
        )
    }

    /// Starts an engine thread: `load` builds the backend there and gives its context capacity, whether it
    /// drafts and its drafts per round; `serve` then runs the jobs until the queue closes.
    pub(crate) fn start_with<B: 'static>(
        queue: usize,
        load: impl FnOnce() -> Result<(B, u32, bool, usize)> + Send + 'static,
        serve: impl FnOnce(B, JobReceiver) + Send + 'static,
    ) -> Result<Arc<Engine>> {
        let request_log = astral_core::settings::var_os("ASTRAL_REQUEST_LOG")
            .map(|path| RequestLog::open(std::path::Path::new(&path)).map_err(|e| AstralError::Invalid(format!("ASTRAL_REQUEST_LOG: {e}"))))
            .transpose()?;
        let (tx, rx) = JobQueue::bounded(queue);
        if let Some(path) = astral_core::settings::var_os("ASTRAL_DRAIN_FILE") {
            let marker = PathBuf::from(path);
            if !marker.is_absolute() || !marker.parent().is_some_and(|dir| dir.is_dir()) {
                return Err(AstralError::Invalid("ASTRAL_DRAIN_FILE: use an absolute name in an existing operator directory".into()));
            }
            tx.pending.lock().unwrap().drain = Some(Drain { marker });
        }
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_done = done.clone();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(u32, bool, usize)>>();
        let handle = std::thread::Builder::new()
            .name("astral-engine".into())
            .spawn(move || {
                let _notify = NotifyDone(worker_done);
                let (b, capacity, draft, k) = match load() {
                    Ok(x) => x,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok((capacity, draft, k)));
                serve(b, rx);
            })
            .map_err(|e| AstralError::Invalid(format!("engine thread: {e}")))?;
        let (capacity, draft, k) = match ready_rx.recv() {
            Ok(Ok(info)) => info,
            Ok(Err(e)) => {
                let _ = handle.join();
                return Err(e);
            }
            Err(_) => {
                let _ = handle.join();
                return Err(AstralError::Invalid("engine thread died while loading".into()));
            }
        };
        Ok(Arc::new(Engine {
            tx,
            capacity,
            draft,
            k,
            request_log,
            worker: Mutex::new(Some(WorkerHandle { handle, done })),
            shutdown_timeout: crate::DEFAULT_SHUTDOWN_TIMEOUT,
            shutdown_deadline: Mutex::new(None),
        }))
    }

    /// Marks the engine as draining in memory (used by shutdown signals even without `ASTRAL_DRAIN_FILE`).
    pub(crate) fn begin_drain(&self) {
        self.tx.pending.lock().unwrap().signal_drain = true;
    }

    /// Records the shutdown deadline so [`Engine::drop`] bounds worker teardown to the same grace period.
    pub(crate) fn set_shutdown_deadline(&self, deadline: Instant) {
        *self.shutdown_deadline.lock().unwrap() = Some(deadline);
    }

    /// Cancels all queued and dispatched jobs, closes the queue, and wakes the worker thread.
    pub(crate) fn cancel_all(&self) {
        let mut p = self.tx.pending.lock().unwrap();
        p.signal_drain = true;
        p.closed = true;
        for job in p.jobs.drain(..) {
            job.cancel.store(true, Ordering::Relaxed);
            let _ = job.cancelled_in_queue();
        }
        p.dispatched.retain(|w| {
            if let Some(cancel) = w.upgrade() {
                cancel.store(true, Ordering::Relaxed);
                true
            } else {
                false
            }
        });
        self.tx.ready.notify_all();
    }

    /// Closes the job queue and joins the `astral-engine` worker thread up to `deadline`.
    /// If the deadline expires while work is still running, remaining jobs are cancelled and a
    /// brief bounded unwind window is waited before detaching so a stuck GPU kernel cannot hang exit.
    pub(crate) fn shutdown(&self, deadline: Instant) {
        {
            let mut p = self.tx.pending.lock().unwrap();
            p.signal_drain = true;
            p.closed = true;
            self.tx.ready.notify_all();
        }
        let Some(worker) = self.worker.lock().ok().and_then(|mut w| w.take()) else {
            return;
        };
        let wait_done = |until: Instant| -> bool {
            let (lock, cvar) = &*worker.done;
            let mut done = lock.lock().unwrap();
            while !*done {
                let now = Instant::now();
                if now >= until {
                    return false;
                }
                done = cvar.wait_timeout(done, until - now).unwrap().0;
            }
            true
        };
        let mut finished = wait_done(deadline);
        if !finished {
            eprintln!("astral: shutdown timeout expired; cancelling remaining engine work");
            self.cancel_all();
            let post_cancel = Duration::from_millis(500).min(self.shutdown_timeout.max(Duration::from_millis(50)));
            finished = wait_done(Instant::now() + post_cancel);
        }
        if finished {
            let _ = worker.handle.join();
        } else {
            eprintln!("astral: engine worker did not exit after cancellation; detaching worker thread");
        }
    }

    /// Whether the engine still takes requests (false once its thread ended).
    pub fn running(&self) -> bool {
        self.tx.pending.lock().is_ok_and(|p| !p.closed)
    }

    /// Detailed readiness state distinguishing a stopped worker, draining, and a full queue.
    pub fn readiness(&self) -> Readiness {
        let Ok(p) = self.tx.pending.lock() else {
            return Readiness::Stopped;
        };
        if p.closed {
            Readiness::Stopped
        } else if p.draining() {
            Readiness::Draining
        } else if p.has_room(self.tx.capacity) {
            Readiness::Ready
        } else {
            Readiness::QueueFull
        }
    }

    /// Whether a new request would be queued now: the engine runs and its queue has room.
    pub fn ready(&self) -> bool {
        self.readiness() == Readiness::Ready
    }

    /// Number of requests currently dispatched to the engine worker.
    pub(crate) fn running_requests(&self) -> usize {
        self.tx.running.load(Ordering::Relaxed)
    }

    /// Number of live requests currently waiting in the queue.
    pub(crate) fn waiting_requests(&self) -> usize {
        self.tx.pending.lock().map_or(0, |p| p.jobs.iter().filter(|j| !j.cancel.load(Ordering::Relaxed)).count())
    }

    pub(super) fn draining(&self) -> bool {
        self.tx.pending.lock().unwrap().draining()
    }

    pub(super) fn has_drain(&self) -> bool {
        self.tx.pending.lock().unwrap().drain.is_some()
    }

    /// Test the marker under the same lock as admission, then sample HTTP
    /// handlers. No new work can slip through while the marker stays present.
    pub(super) fn drain_status(&self, handlers: impl FnOnce() -> usize) -> Option<(u16, serde_json::Value)> {
        let p = self.tx.pending.lock().unwrap();
        let drain = p.drain.as_ref()?;
        let requested = drain.requested().ok().map(|r| r || p.signal_drain);
        let queued = p.jobs.iter().filter(|j| !j.cancel.load(Ordering::Relaxed)).count();
        let dispatched = p.dispatched.iter().filter(|w| w.strong_count() != 0).count();
        let handlers = handlers();
        let drained = !p.closed && requested == Some(true) && queued == 0 && dispatched == 0 && handlers == 0;
        drop(p);
        let recording = self.request_log.as_ref().map(RequestLog::recording);
        Some((
            if drained { 200 } else { 503 },
            json!({
                "requested":requested, "queued":queued, "dispatched":dispatched, "handlers":handlers, "drained":drained, "recording":recording,
            }),
        ))
    }

    /// Queues a request; `Err` when the queue is full, draining, or stopped (the caller answers 503).
    pub fn submit(&self, job: Job) -> std::result::Result<(), SubmitError> {
        self.tx.submit(job)
    }

    pub fn request_trace(&self, boot: u64, id: &str) -> Option<RequestTrace> {
        self.request_log.as_ref().map(|log| log.request(boot, id))
    }

    /// Positions a request needs beyond its prompt and output (a speculative round may write
    /// up to k + 1 positions past the last one it keeps).
    pub fn request_room(&self, prompt: usize, speculative: bool) -> (bool, usize) {
        let use_draft = self.draft && speculative;
        let margin = if use_draft { self.k.saturating_add(2) } else { 1 };
        (use_draft, (self.capacity as usize).saturating_sub(prompt.saturating_add(margin)))
    }
}

fn load(cfg: &EngineConfig) -> Result<Session> {
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let g = astral_loader::open_model(&cfg.gguf)?;
    let t = std::time::Instant::now();
    let w = Weights::load(&ctx, &g)?;
    eprintln!("astral: loaded {:.2} GB of weights in {:.1} s", w.bytes as f64 / 1e9, t.elapsed().as_secs_f64());
    let mut s = Session::new(&ctx, w, cfg.ctx)?;
    if let Some(dir) = &cfg.draft {
        s.enable_spec(dir, cfg.k)?;
        if let Some((alt, from)) = &cfg.draft_alt {
            s.enable_spec_alt(alt, cfg.k, *from)?;
        }
    }
    // Warm-up: capture the decode / speculative graphs before the first request.
    let warm = [200028u32, 760, 6511, 314];
    s.prefill_target(&warm)?;
    let mut t = 0;
    for _ in 0..4 {
        t = s.step(t)?;
    }
    s.reset()?;
    if s.spec_enabled() {
        s.spec_begin(&warm)?;
        for _ in 0..4 {
            s.spec_next()?;
        }
        s.reset()?;
        // The alternative draft (long contexts) too, with the same short prompt.
        if s.spec_has_alt() {
            s.spec_swap();
            s.spec_begin_as_is(&warm)?;
            for _ in 0..4 {
                s.spec_next()?;
            }
            s.reset()?;
            s.spec_swap();
        }
    }
    s.enable_prefix();
    Ok(s)
}

fn run(s: &mut Session, rx: JobReceiver) {
    while let Ok(job) = rx.recv() {
        if let Err(e) = run_job(s, &job) {
            let _ = job.tx.send(Event::Error(e.to_string()));
        }
    }
}

fn run_job(s: &mut Session, job: &Job) -> Result<()> {
    if job.prompt.is_empty() || job.max_tokens == 0 {
        if let Some(trace) = &job.trace {
            trace.record(
                "request_end",
                json!({
                    "phase": "worker", "finish": "length",
                    "committed_end": 0, "worker_enqueued_tokens": 0,
                }),
            );
        }
        let _ = job.tx.send(Event::Done { finish: "length", cached: 0 });
        return Ok(());
    }
    if job.cancelled_in_queue() {
        return Ok(());
    }
    let mut n = 0usize;
    let mut cached = 0usize;
    let mut ready = false;
    let result = (|| {
        let use_draft = job.use_draft && s.spec_enabled();
        cached = s.begin_request(&job.prompt, use_draft, job.salt)?;
        ready = true;
        if let Some(trace) = &job.trace {
            s.attach_request_trace(trace.clone(), use_draft);
        }
        s.set_sampling(job.sampling)?;
        run_tokens(s, job, use_draft, cached, &mut n)
    })();
    if result.is_err() {
        s.forget_prefix();
    }
    if let Some(trace) = &job.trace {
        s.detach_request_trace();
        trace.record(
            "request_end",
            json!({
                "phase": "worker", "finish": result.as_ref().ok().copied().unwrap_or("error"),
                "committed_end": if ready { s.pos } else { 0 }, "worker_enqueued_tokens": n, "cached": cached,
            }),
        );
    }
    let finish = result?;
    if finish != "cancelled" {
        let _ = job.tx.send(Event::Done { finish, cached });
    }
    Ok(())
}

/// Generates for `job`, whose first `cached` prompt tokens the session already holds.
fn run_tokens(s: &mut Session, job: &Job, use_draft: bool, cached: usize, n: &mut usize) -> Result<&'static str> {
    // Emits one token; false when the request is over (stop token, length or a cancel).
    let mut emit = |t: u32| -> Option<&'static str> {
        if job.stop_ids.contains(&t) || job.halt.load(Ordering::Relaxed) {
            return Some("stop");
        }
        if job.cancel.load(Ordering::Relaxed) || job.tx.send(Event::Token(t)).is_err() {
            return Some("cancelled");
        }
        *n += 1;
        if *n >= job.max_tokens {
            return Some("length");
        }
        None
    };
    let finish = if use_draft {
        let Some(first) = s.spec_begin_cancellable(&job.prompt[cached..], || job.cancel.load(Ordering::Relaxed))? else { return Ok("cancelled") };
        let mut fin = emit(first);
        while fin.is_none() {
            let r = s.spec_next()?;
            if r.is_empty() {
                fin = Some("length");
                break;
            }
            for t in r {
                fin = emit(t);
                if fin.is_some() {
                    break;
                }
            }
        }
        fin
    } else {
        let Some(mut t) = s.prefill_cancellable(&job.prompt[cached..], false, || job.cancel.load(Ordering::Relaxed))? else { return Ok("cancelled") };
        let mut fin = emit(t);
        while fin.is_none() {
            if s.pos >= s.capacity() {
                fin = Some("length");
                break;
            }
            t = s.step(t)?;
            fin = emit(t);
        }
        fin
    };
    Ok(finish.unwrap_or("length"))
}

#[cfg(test)]
mod room_tests {
    use super::*;

    #[test]
    fn only_speculative_jobs_reserve_verify_positions() {
        let (mut engine, _rx) = Engine::test_engine();
        let e = Arc::get_mut(&mut engine).unwrap();
        assert_eq!(e.request_room(8100, true), (false, 91));
        e.draft = true;
        e.k = 6;
        assert_eq!(e.request_room(8100, false), (false, 91));
        assert_eq!(e.request_room(8100, true), (true, 84));
        assert_eq!(e.request_room(8192, false), (false, 0));
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    fn job(token: u32) -> Job {
        Job {
            prompt: Arc::from([token]),
            salt: 0,
            max_tokens: 1,
            stop_ids: vec![],
            use_draft: false,
            sampling: None,
            top_k: 0,
            cancel: Arc::new(AtomicBool::new(false)),
            halt: Arc::default(),
            tx: mpsc::channel().0,
            trace: None,
            class: Class::Interactive,
            marks: vec![],
            queued: Instant::now(),
            yields: 0,
            anchors: Vec::new(),
            think: None,
            names: None,
            id: 0,
            active: None,
        }
    }

    #[test]
    fn readiness_counts_only_live_jobs_without_reaping_them() {
        let (engine, rx) = Engine::test_engine();
        let first = job(1);
        let cancelled = first.cancel.clone();
        engine.submit(first).unwrap();
        assert!(!engine.ready());
        assert!(engine.submit(job(2)).is_err());
        cancelled.store(true, Ordering::Relaxed);
        assert!(engine.ready());
        assert_eq!(engine.tx.pending.lock().unwrap().jobs.len(), 1);
        engine.submit(job(3)).unwrap();
        assert!(!engine.ready());
        let last = rx.recv().unwrap();
        assert_eq!(&*last.prompt, [3]);
        assert!(engine.ready());
        drop(rx);
        assert!(!engine.ready());
        assert!(engine.submit(job(4)).is_err());
    }

    #[test]
    fn expired_job_releases_capacity_without_reordering_live_jobs() {
        let (q, rx) = JobQueue::bounded(2);
        let expired = job(2);
        let flag = expired.cancel.clone();
        q.submit(job(1)).unwrap();
        q.submit(expired).unwrap();
        assert!(q.submit(job(3)).is_err());
        flag.store(true, Ordering::Relaxed);
        q.submit(job(3)).unwrap();
        assert_eq!(&*rx.recv().unwrap().prompt, [1]);
        assert_eq!(&*rx.recv().unwrap().prompt, [3]);
        drop(rx);
        assert!(q.submit(job(4)).is_err());
    }

    #[test]
    fn try_recv_takes_the_first_job_allowed_and_leaves_the_others() {
        // KV-2: a job that may not run yet stays where it is in the queue.
        let (q, rx) = JobQueue::bounded(4);
        assert!(rx.try_recv(|_| true).is_none());
        for t in 1..4 {
            q.submit(job(t)).unwrap();
        }
        assert!(rx.try_recv(|_| false).is_none());
        assert_eq!(&*rx.try_recv(|j| j.prompt[0] > 1).unwrap().prompt, [2]);
        assert_eq!((&*rx.recv().unwrap().prompt, &*rx.recv().unwrap().prompt), (&[1][..], &[3][..]));
    }

    #[test]
    fn take_if_and_try_recv_admit_short_circuit_in_fifo_and_sched_order() {
        // FIFO mode: stop at the first matching job without inspecting later jobs.
        let (q, rx) = JobQueue::bounded(4);
        for t in 1..=4 {
            q.submit(job(t)).unwrap();
        }
        let mut seen = Vec::new();
        let got = rx.try_recv(|j| {
            seen.push(j.prompt[0]);
            j.prompt[0] == 2
        });
        assert_eq!(&*got.unwrap().prompt, [2]);
        assert_eq!(seen, [1, 2]);

        let mut seen = Vec::new();
        let got = rx.try_recv_admit(|c| {
            seen.push(c.prompt[0]);
            c.prompt[0] == 3
        });
        assert_eq!(&*got.unwrap().prompt, [3]);
        assert_eq!(seen, [1, 3]);

        // ASTRAL_SCHED=1 mode: inspect in exact `pick` priority order and stop at the first match.
        let (q, rx) = JobQueue::bounded(6);
        q.pending.lock().unwrap().sched = true;
        let now = Instant::now();

        // 1: background (low cost, short wait) -> lowest priority
        let mut bg = job(10);
        bg.class = Class::Background;
        bg.queued = now;

        // 2: interactive expensive (cost 10, waited 0s)
        let mut it_hi = Job::new_for_test(vec![20; 10]);
        it_hi.queued = now;

        // 3: interactive cheap (cost 2, waited 0s) -> beats it_hi
        let mut it_lo = Job::new_for_test(vec![30; 2]);
        it_lo.queued = now;

        // 4: background promoted (waited 61s >= PROMOTE and >= FORCE) -> highest priority
        let mut bg_promoted = job(40);
        bg_promoted.class = Class::Background;
        bg_promoted.queued = now.checked_sub(Duration::from_secs(61)).unwrap();

        for j in [bg, it_hi, it_lo, bg_promoted] {
            q.submit(j).unwrap();
        }

        // First match is `it_lo` (prompt[0] == 30): must visit `bg_promoted` (40) then `it_lo` (30), and stop before `it_hi` (20) and `bg` (10).
        let mut seen = Vec::new();
        let got = rx.try_recv_admit(|c| {
            seen.push(c.prompt[0]);
            c.prompt[0] == 30
        });
        assert_eq!(got.unwrap().prompt[0], 30);
        assert_eq!(seen, [40, 30]);

        // Same short-circuiting via Pending::take_if directly.
        let mut seen = Vec::new();
        let got = rx.try_recv(|j| {
            seen.push(j.prompt[0]);
            j.prompt[0] == 20
        });
        assert_eq!(got.unwrap().prompt[0], 20);
        assert_eq!(seen, [40, 20]);
    }

    #[test]
    fn try_recv_admit_advances_when_snapshotted_job_cancels_before_claim() {
        let (q, rx) = JobQueue::bounded(4);
        let first = job(1);
        let first_cancel = first.cancel.clone();
        q.submit(first).unwrap();
        q.submit(job(2)).unwrap();
        q.submit(job(3)).unwrap();

        let mut seen = Vec::new();
        let got = rx.try_recv_admit(|c| {
            seen.push(c.prompt[0]);
            if c.prompt[0] == 1 {
                // Client disconnects after Phase 1 snapshot and before Phase 3 claim.
                first_cancel.store(true, Ordering::Relaxed);
            }
            true
        });
        assert_eq!(&*got.unwrap().prompt, [2]);
        assert_eq!(seen, [1, 2]);
        assert_eq!(&*rx.recv().unwrap().prompt, [3]);
        assert!(rx.try_recv(|_| true).is_none());
    }

    #[test]
    fn try_recv_admit_does_not_hold_pending_mutex_during_predicate() {
        let (engine, rx) = Engine::test_engine_with_capacity(4);
        engine.submit(job(1)).unwrap();

        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let entered_w = entered.clone();
        let release_w = release.clone();

        let worker = std::thread::spawn(move || {
            let claimed = rx.try_recv_admit(|c| {
                if c.prompt[0] == 1 {
                    entered_w.wait();
                    release_w.wait();
                }
                true
            });
            (rx, claimed)
        });

        // Wait until the worker is inside the admission fit predicate.
        entered.wait();
        // Both readiness() and submit() lock JobQueue::pending; if the worker held the mutex, this would deadlock.
        assert_eq!(engine.readiness(), Readiness::Ready);
        assert_eq!(engine.waiting_requests(), 1);
        engine.submit(job(2)).unwrap();
        assert_eq!(engine.waiting_requests(), 2);
        release.wait();

        let (_rx, claimed) = worker.join().unwrap();
        assert_eq!(&*claimed.unwrap().prompt, [1]);
        assert_eq!(engine.waiting_requests(), 1);
    }

    #[test]
    fn recv_timeout_waits_at_most_its_time() {
        // Q4-24: no job: None after the wait; a queued job comes back at once.
        let (q, rx) = JobQueue::bounded(2);
        let t = Instant::now();
        assert!(matches!(rx.recv_timeout(Duration::from_millis(30)), Ok(None)));
        assert!(t.elapsed() >= Duration::from_millis(30));
        q.submit(job(5)).unwrap();
        assert_eq!(&*rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().prompt, [5]);
    }

    #[test]
    fn queue_trace_reports_cancel_before_any_kv_work() {
        let key = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p = std::env::temp_dir().join(format!("astral-queue-trace-{}-{key}.jsonl", std::process::id()));
        let log = RequestLog::open(&p).unwrap();
        let (q, rx) = JobQueue::bounded(1);
        let mut cancelled = job(1);
        cancelled.trace = Some(log.request(9, "cmpl-1"));
        let flag = cancelled.cancel.clone();
        q.submit(cancelled).unwrap();
        flag.store(true, Ordering::Relaxed);
        q.submit(job(2)).unwrap();
        assert_eq!(&*rx.recv().unwrap().prompt, [2]);
        drop(log);
        let lines = std::fs::read_to_string(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        let records: Vec<serde_json::Value> = lines.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0]["event"], "request_queued");
        assert_eq!(records[1]["event"], "request_end");
        assert_eq!(records[1]["request_id"], "cmpl-1");
        assert_eq!(records[1]["boot"], "0000000000000009");
        assert_eq!(
            records[1]["data"],
            json!({
                "phase": "queue", "finish": "cancelled", "committed_end": 0, "worker_enqueued_tokens": 0,
            })
        );
    }

    #[test]
    fn a_quiet_worker_and_a_requeued_job_prevent_drain_even_without_logs() {
        let (engine, rx) = Engine::test_engine();
        let marker = std::env::temp_dir().join(format!("astral-drain-{}-{}", std::process::id(), crate::boot_id()));
        let status = || engine.drain_status(|| 0).unwrap();
        assert!(engine.drain_status(|| 0).is_none());
        engine.tx.pending.lock().unwrap().drain = Some(Drain { marker: marker.clone() });
        assert_eq!(status().0, 503);
        engine.submit(job(1)).unwrap();
        let active = rx.recv().unwrap();
        assert_eq!(engine.running_requests(), 1);
        std::fs::write(&marker, []).unwrap();
        assert!(!engine.ready());
        assert!(engine.submit(job(2)).is_err());
        assert_eq!(status().1["dispatched"], 1);
        assert_eq!(status().0, 503);
        rx.requeue(active);
        assert_eq!(engine.running_requests(), 0);
        assert_eq!(status().1["queued"], 1);
        assert_eq!(status().1["dispatched"], 0);
        assert_eq!(status().0, 503);
        let active = rx.recv().unwrap();
        active.cancel.store(true, Ordering::Relaxed);
        assert_eq!(status().0, 503);
        drop(active);
        assert_eq!(engine.running_requests(), 0);
        assert_eq!(engine.drain_status(|| 1).unwrap().0, 503);
        assert_eq!(status().0, 200);
        assert_eq!(status().1["recording"], serde_json::Value::Null);
        std::fs::remove_file(&marker).unwrap();
        assert!(engine.ready());
        assert_eq!(status().0, 503);
        std::fs::create_dir(&marker).unwrap();
        assert_eq!(status().0, 503);
        assert!(!engine.ready());
        std::fs::remove_dir(&marker).unwrap();
    }

    #[test]
    fn dropping_engine_wakes_waiting_worker() {
        let (engine, reader) = Engine::test_engine();
        let worker = std::thread::spawn(move || reader.recv().is_err());
        drop(engine);
        assert!(worker.join().unwrap());
    }

    #[test]
    fn signal_drain_blocks_readiness_and_submission_without_drain_file() {
        let (engine, _rx) = Engine::test_engine();
        assert!(engine.ready());
        assert!(!engine.draining());
        assert!(engine.drain_status(|| 0).is_none());

        engine.begin_drain();
        assert!(engine.draining());
        assert!(!engine.ready());
        assert_eq!(engine.submit(job(1)).unwrap_err(), SubmitError::Draining);
        // Without ASTRAL_DRAIN_FILE, /drained stays disabled.
        assert!(engine.drain_status(|| 0).is_none());
    }

    #[test]
    fn engine_drop_joins_worker_thread_and_runs_backend_destructor() {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let backend_dropped = Arc::new(AtomicBool::new(false));
        let flag = backend_dropped.clone();
        let (ran_tx, ran_rx) = mpsc::channel();
        let engine = Engine::start_with(
            4,
            move || Ok((DropFlag(flag), 1024, false, 0)),
            move |_backend, rx| {
                while let Ok(job) = rx.recv() {
                    let _ = job.tx.send(Event::Done { finish: "stop", cached: 0 });
                    let _ = ran_tx.send(());
                }
                // Simulate brief cleanup work before backend drops.
                std::thread::sleep(Duration::from_millis(30));
            },
        )
        .unwrap();

        engine.submit(job(1)).unwrap();
        ran_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(!backend_dropped.load(Ordering::SeqCst));
        drop(engine);
        // Engine::drop must have joined the astral-engine worker thread before returning.
        assert!(backend_dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn engine_shutdown_cancels_queued_and_dispatched_jobs_on_timeout_expiry() {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let backend_dropped = Arc::new(AtomicBool::new(false));
        let flag = backend_dropped.clone();
        let (started_tx, started_rx) = mpsc::channel();
        let engine = Engine::start_with(
            4,
            move || Ok((DropFlag(flag), 1024, false, 0)),
            move |_backend, rx| {
                if let Ok(active) = rx.recv() {
                    let _ = started_tx.send(());
                    while !active.cancel.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
            },
        )
        .unwrap();

        let job1 = job(1);
        let cancel1 = job1.cancel.clone();
        let job2 = job(2);
        let cancel2 = job2.cancel.clone();
        engine.submit(job1).unwrap();
        engine.submit(job2).unwrap();
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let t0 = Instant::now();
        engine.set_shutdown_deadline(Instant::now() + Duration::from_millis(40));
        drop(engine);

        assert!(cancel1.load(Ordering::Relaxed), "dispatched job should be cancelled on timeout");
        assert!(cancel2.load(Ordering::Relaxed), "queued job should be cancelled on timeout");
        assert!(backend_dropped.load(Ordering::SeqCst), "worker should unwind and be joined after cancel");
        assert!(t0.elapsed() < Duration::from_secs(2), "shutdown took too long: {:?}", t0.elapsed());
    }

    #[test]
    fn engine_shutdown_does_not_hang_on_wedged_worker() {
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_release = release.clone();
        let (started_tx, started_rx) = mpsc::channel();
        let mut engine = Engine::start_with(
            2,
            || Ok(((), 1024, false, 0)),
            move |(), rx| {
                let _job = rx.recv();
                let _ = started_tx.send(());
                let (lock, cvar) = &*worker_release;
                let mut go = lock.lock().unwrap();
                while !*go {
                    go = cvar.wait(go).unwrap();
                }
            },
        )
        .unwrap();
        Arc::get_mut(&mut engine).unwrap().shutdown_timeout = Duration::from_millis(50);

        engine.submit(job(1)).unwrap();
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let t0 = Instant::now();
        engine.set_shutdown_deadline(Instant::now() + Duration::from_millis(30));
        drop(engine);
        assert!(t0.elapsed() < Duration::from_secs(2), "wedged worker hung Engine::drop: {:?}", t0.elapsed());

        *release.0.lock().unwrap() = true;
        release.1.notify_all();
    }
}

#[cfg(test)]
mod sched_tests {
    use super::*;

    fn w(class: Class, cost: usize, waited_s: f64) -> Waiting {
        Waiting { class, cost, waited: Duration::from_secs_f64(waited_s) }
    }

    #[test]
    fn class_comes_from_the_priority_header_then_the_codex_subagent_header() {
        assert_eq!(Class::from_headers(None, None), Class::Interactive);
        assert_eq!(Class::from_headers(Some(" Background "), None), Class::Background);
        assert_eq!(Class::from_headers(Some("interactive"), Some("collab_spawn")), Class::Interactive);
        assert_eq!(Class::from_headers(Some("bogus"), Some("review")), Class::Background);
        assert_eq!(Class::from_headers(None, Some("memory_consolidation")), Class::Background);
        assert_eq!(Class::from_headers(None, Some("thread_spawn")), Class::Background);
        // Compaction blocks the user's next turn: interactive. Unknown values too.
        assert_eq!(Class::from_headers(None, Some("compact")), Class::Interactive);
        assert_eq!(Class::from_headers(None, Some("something_new")), Class::Interactive);
    }

    #[test]
    fn cost_takes_off_the_longest_marked_prefix_a_known_conversation_shares() {
        let a: Vec<u32> = (0..5000).collect();
        let mut b = a[..3000].to_vec();
        b.extend(9000..9500u32);
        let ma = prefix_marks(&a, 0);
        assert!(prefix_marks(&a, 7).iter().all(|m| !ma.contains(m)));
        assert_eq!(ma.len(), 4);
        assert_eq!(prefix_marks(&b, 0)[..2], ma[..2]);
        assert_ne!(prefix_marks(&b, 0)[2], ma[2]);
        let known: HashSet<u64> = ma.iter().copied().collect();
        let mut j = Job::new_for_test(b.clone());
        j.marks = prefix_marks(&b, 0);
        // b shares 3000 tokens with a; the marks at 1024 and 2048 match, the one at 3072 does not.
        assert_eq!(j.cost(&known), 3500 - 2048);
        assert_eq!(j.cost(&HashSet::new()), 3500);
    }

    #[test]
    fn pick_takes_the_class_then_the_forced_then_the_cheapest_after_aging() {
        assert_eq!(pick(&[]), None);
        // Interactive first, whatever the cost.
        assert_eq!(pick(&[w(Class::Background, 10, 5.0), w(Class::Interactive, 100_000, 0.0)]), Some(1));
        // A background job that waited 60 s runs as interactive, and having waited 30 s it goes first.
        assert_eq!(pick(&[w(Class::Interactive, 10, 1.0), w(Class::Background, 100_000, 61.0)]), Some(1));
        // Waited 30 s: first, however expensive.
        assert_eq!(pick(&[w(Class::Interactive, 200_000, 31.0), w(Class::Interactive, 1_000, 0.0)]), Some(0));
        // Two forced: the longest waiting.
        assert_eq!(pick(&[w(Class::Interactive, 1, 31.0), w(Class::Interactive, 2, 40.0)]), Some(1));
        // Aging: 40K waited 5 s scores 40,000 - 20,480 < 20,000.
        assert_eq!(pick(&[w(Class::Interactive, 20_000, 0.0), w(Class::Interactive, 40_000, 5.0)]), Some(1));
        assert_eq!(pick(&[w(Class::Interactive, 20_000, 0.0), w(Class::Interactive, 40_000, 4.0)]), Some(0));
        // Equal scores: the longest waiting (FIFO among equals).
        assert_eq!(pick(&[w(Class::Interactive, 5, 0.0), w(Class::Interactive, 5, 0.0)]), Some(0));
    }

    #[test]
    fn a_running_job_gives_way_to_a_better_class_or_a_much_cheaper_job_a_bounded_number_of_times() {
        let bg = w(Class::Background, 0, 1.0);
        let it = w(Class::Interactive, 0, 1.0);
        assert!(yields_to(&bg, 100, 0, &[w(Class::Interactive, 50_000, 0.0)]));
        assert!(!yields_to(&bg, 100, 2, &[w(Class::Interactive, 50_000, 0.0)]));
        assert!(!yields_to(&it, 100_000, 0, &[w(Class::Background, 10, 0.0)]));
        // Same class: a quarter of the tokens left, at least 8192 left.
        assert!(yields_to(&it, 20_000, 0, &[w(Class::Interactive, 4_000, 0.0)]));
        assert!(!yields_to(&it, 20_000, 0, &[w(Class::Interactive, 5_000, 0.0)]));
        assert!(!yields_to(&it, 8_000, 0, &[w(Class::Interactive, 100, 0.0)]));
        // A job that waited 30 s itself, or a background one promoted at 60 s, gives way to no job of its class.
        assert!(!yields_to(&w(Class::Interactive, 0, 31.0), 100_000, 0, &[w(Class::Interactive, 10, 0.0)]));
        assert!(!yields_to(&w(Class::Background, 0, 61.0), 100_000, 0, &[w(Class::Interactive, 10, 0.0)]));
    }

    /// One closed-loop foreground client (its next request comes as the last one ends: the GPU never idles) and background
    /// sub-agents arriving over time: each background job starts within 60 s plus one foreground job plus the background jobs
    /// that started while it waited; the foreground client keeps being served.
    #[test]
    fn under_steady_foreground_load_every_background_job_starts_within_the_cap() {
        let fg = |k: u64| (2_000 + (k * 7_919) % 6_000) as usize; // foreground costs 2,000..8,000 tokens
        let ms_of = |cost: usize| (cost as f64 * 0.08) as u64 + 300; // 0.08 ms a prefill token + 0.3 s of decode
        let mut bg: Vec<(u64, usize)> = (0..8).map(|i| (i * 7_000, 20_000 + (i as usize % 3) * 10_000)).collect(); // (arrival ms, cost)
        bg.sort();
        let (mut now, mut k) = (0u64, 0u64);
        let mut queue: Vec<(Class, usize, u64, Option<usize>)> = vec![(Class::Interactive, fg(0), 0, None)]; // (class, cost, queued, bg index)
        let mut started: Vec<Option<u64>> = vec![None; bg.len()];
        let mut bg_runs: Vec<(u64, u64)> = Vec::new(); // (start, ms) of background runs
        let (mut fg_done, mut max_fg_ms) = (0, 0u64);
        let mut next_bg = 0;
        while now < 400_000 && started.iter().any(Option::is_none) {
            while next_bg < bg.len() && bg[next_bg].0 <= now {
                queue.push((Class::Background, bg[next_bg].1, bg[next_bg].0, Some(next_bg)));
                next_bg += 1;
            }
            let ws: Vec<Waiting> = queue.iter().map(|&(c, cost, q, _)| Waiting { class: c, cost, waited: Duration::from_millis(now - q) }).collect();
            let Some(i) = pick(&ws) else {
                now = bg[next_bg].0;
                continue;
            };
            let (_, cost, _, b) = queue.remove(i);
            let ms = ms_of(cost);
            match b {
                Some(b) => {
                    started[b] = Some(now);
                    bg_runs.push((now, ms));
                }
                None => {
                    fg_done += 1;
                    max_fg_ms = max_fg_ms.max(ms);
                }
            }
            now += ms;
            if b.is_none() {
                k += 1;
                queue.push((Class::Interactive, fg(k), now, None));
            }
        }
        assert!(fg_done > 100, "foreground starved: {fg_done}");
        for (b, &(arrival, _)) in bg.iter().enumerate() {
            let s = started[b].expect("a background job never started");
            let ahead: u64 = bg_runs.iter().filter(|&&(t, _)| t >= arrival && t < s).map(|&(_, ms)| ms).sum();
            assert!(s - arrival <= 60_000 + max_fg_ms + ahead, "background {b}: waited {} ms (cap {})", s - arrival, 60_000 + max_fg_ms + ahead);
        }
    }

    #[test]
    fn a_requeued_job_does_not_lift_the_capacity() {
        let job = |t: u32| Job::new_for_test(vec![t]);
        let (q, rx) = JobQueue::bounded(2);
        q.submit(job(1)).unwrap();
        let running = rx.recv().unwrap();
        q.submit(job(2)).unwrap();
        q.submit(job(3)).unwrap();
        rx.requeue(running);
        for t in 4..8 {
            assert!(q.submit(job(t)).is_err(), "{t}");
        }
        assert_eq!(&*rx.recv().unwrap().prompt, [1]);
        assert!(q.submit(job(8)).is_err());
        assert_eq!(&*rx.recv().unwrap().prompt, [2]);
        q.submit(job(9)).unwrap();
        assert_eq!((&*rx.recv().unwrap().prompt, &*rx.recv().unwrap().prompt), (&[3][..], &[9][..]));
    }

    #[test]
    fn a_requeued_job_keeps_its_queued_time_and_counts_its_yields() {
        let (q, rx) = JobQueue::bounded(4);
        let mut j = Job::new_for_test(vec![7]);
        let t0 = j.queued;
        j.class = Class::Background;
        q.submit(j).unwrap();
        let j = rx.recv().unwrap();
        rx.requeue(j);
        let j = rx.recv().unwrap();
        assert_eq!((j.yields, j.queued), (1, t0));
    }
}
