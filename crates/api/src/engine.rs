// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The engine thread: owns the GPU session (and the DSpark draft), runs one request at a
//! time from a bounded queue and streams tokens back over a per-request channel. A dropped
//! receiver cancels its request at the next token or round.

use astral_core::{AstralError, Result};
use astral_model::inkling::{Session, Weights};
use astral_model::request_log::{RequestLog, RequestTrace};
use serde_json::json;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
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

pub struct Job {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    pub stop_ids: Vec<u32>,
    pub use_draft: bool,
    /// `(temperature, top_p, seed)`; None: greedy.
    pub sampling: Option<(f32, f32, u64)>,
    /// Q4-21 (audit F4): the request's top_k (0: off), before top_p; the Qwen4 engine applies it.
    pub top_k: u32,
    /// Set when the client is gone: the job is dropped before its prefill, or at the next token.
    pub cancel: Arc<AtomicBool>,
    pub tx: Sender<Event>,
    pub trace: Option<RequestTrace>,
}

impl Job {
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

#[derive(Default)]
struct Pending {
    jobs: VecDeque<Job>,
    closed: bool,
}

struct JobQueue {
    capacity: usize,
    pending: Mutex<Pending>,
    ready: Condvar,
}

pub(super) struct JobReceiver(Arc<JobQueue>);

impl JobQueue {
    fn bounded(capacity: usize) -> (Arc<Self>, JobReceiver) {
        let queue = Arc::new(Self { capacity: capacity.max(1), pending: Mutex::default(), ready: Condvar::new() });
        (queue.clone(), JobReceiver(queue))
    }

    fn submit(&self, job: Job) -> std::result::Result<(), String> {
        let mut p = self.pending.lock().unwrap();
        if p.closed {
            return Err("engine stopped".into());
        }
        if p.jobs.len() == self.capacity {
            p.jobs.retain(|j| !j.cancelled_in_queue());
            if p.jobs.len() == self.capacity {
                return Err("server busy: request queue is full".into());
            }
        }
        if let Some(trace) = &job.trace {
            trace.record(
                "request_queued",
                json!({
                    "mode": if job.use_draft { "spec" } else { "plain" },
                    "prompt_tokens": job.prompt.len(), "max_tokens": job.max_tokens,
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
            if let Some(job) = p.jobs.pop_front() {
                if !job.cancelled_in_queue() {
                    return Ok(job);
                }
            } else if p.closed {
                return Err(mpsc::RecvError);
            } else {
                p = self.0.ready.wait(p).unwrap();
            }
        }
    }

    /// Q4-24: [`JobReceiver::recv`] waiting at most `d`: Ok(None) when no job came by then.
    pub(super) fn recv_timeout(&self, d: Duration) -> std::result::Result<Option<Job>, mpsc::RecvError> {
        let deadline = Instant::now() + d;
        let mut p = self.0.pending.lock().unwrap();
        loop {
            if let Some(job) = p.jobs.pop_front() {
                if !job.cancelled_in_queue() {
                    return Ok(Some(job));
                }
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

pub struct Engine {
    tx: Arc<JobQueue>,
    pub capacity: u32,
    pub draft: bool,
    pub k: usize,
    request_log: Option<RequestLog>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.tx.pending.lock().unwrap().closed = true;
        self.tx.ready.notify_one();
    }
}

impl Engine {
    #[cfg(test)]
    pub(super) fn test_engine() -> (Arc<Self>, JobReceiver) {
        let (tx, rx) = JobQueue::bounded(1);
        (Arc::new(Self { tx, capacity: 8192, draft: false, k: 0, request_log: None }), rx)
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
        let request_log =
            std::env::var_os("ASTRAL_REQUEST_LOG").map(|path| RequestLog::open(std::path::Path::new(&path)).map_err(|e| AstralError::Invalid(format!("ASTRAL_REQUEST_LOG: {e}")))).transpose()?;
        let (tx, rx) = JobQueue::bounded(queue);
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(u32, bool, usize)>>();
        std::thread::Builder::new()
            .name("astral-engine".into())
            .spawn(move || {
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
        let (capacity, draft, k) = ready_rx.recv().map_err(|_| AstralError::Invalid("engine thread died while loading".into()))??;
        Ok(Arc::new(Engine { tx, capacity, draft, k, request_log }))
    }

    /// Whether a new request would be queued now: the engine runs and its queue has room.
    pub fn ready(&self) -> bool {
        let p = self.tx.pending.lock().unwrap();
        !p.closed && p.jobs.len() < self.tx.capacity
    }

    /// Queues a request; `Err` when the queue is full (the caller answers 503).
    pub fn submit(&self, job: Job) -> std::result::Result<(), String> {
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
    let mut reset = false;
    let result = (|| {
        s.reset()?;
        reset = true;
        let use_draft = job.use_draft && s.spec_enabled();
        if let Some(trace) = &job.trace {
            s.attach_request_trace(trace.clone(), use_draft);
        }
        s.set_sampling(job.sampling)?;
        run_tokens(s, job, use_draft, &mut n)
    })();
    if let Some(trace) = &job.trace {
        s.detach_request_trace();
        trace.record(
            "request_end",
            json!({
                "phase": "worker", "finish": result.as_ref().ok().copied().unwrap_or("error"),
                "committed_end": if reset { s.pos } else { 0 }, "worker_enqueued_tokens": n,
            }),
        );
    }
    let finish = result?;
    if finish != "cancelled" {
        let _ = job.tx.send(Event::Done { finish, cached: 0 });
    }
    Ok(())
}

fn run_tokens(s: &mut Session, job: &Job, use_draft: bool, n: &mut usize) -> Result<&'static str> {
    // Emits one token; false when the request is over (stop token, length or a cancel).
    let mut emit = |t: u32| -> Option<&'static str> {
        if job.stop_ids.contains(&t) {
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
        let Some(first) = s.spec_begin_cancellable(&job.prompt, || job.cancel.load(Ordering::Relaxed))? else { return Ok("cancelled") };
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
        let Some(mut t) = s.prefill_cancellable(&job.prompt, false, || job.cancel.load(Ordering::Relaxed))? else { return Ok("cancelled") };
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
        Job { prompt: vec![token], max_tokens: 1, stop_ids: vec![], use_draft: false, sampling: None, top_k: 0, cancel: Arc::new(AtomicBool::new(false)), tx: mpsc::channel().0, trace: None }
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
        assert_eq!(rx.recv().unwrap().prompt, [1]);
        assert_eq!(rx.recv().unwrap().prompt, [3]);
        drop(rx);
        assert!(q.submit(job(4)).is_err());
    }

    #[test]
    fn recv_timeout_waits_at_most_its_time() {
        // Q4-24: no job: None after the wait; a queued job comes back at once.
        let (q, rx) = JobQueue::bounded(2);
        let t = Instant::now();
        assert!(matches!(rx.recv_timeout(Duration::from_millis(30)), Ok(None)));
        assert!(t.elapsed() >= Duration::from_millis(30));
        q.submit(job(5)).unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().prompt, [5]);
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
        assert_eq!(rx.recv().unwrap().prompt, [2]);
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
    fn dropping_engine_wakes_waiting_worker() {
        let (engine, reader) = Engine::test_engine();
        let worker = std::thread::spawn(move || reader.recv().is_err());
        drop(engine);
        assert!(worker.join().unwrap());
    }
}
