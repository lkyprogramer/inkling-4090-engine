// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The engine thread: owns the GPU session (and the DSpark draft), runs one request at a
//! time from a bounded queue and streams tokens back over a per-request channel. A dropped
//! receiver cancels its request at the next token or round.

use astral_core::{AstralError, Result};
use astral_model::inkling::{Session, Weights};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};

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
    /// The request finished: "stop" (a stop token) or "length".
    Done {
        finish: &'static str,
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
    /// Set when the client is gone: the job is dropped before its prefill, or at the next token.
    pub cancel: Arc<AtomicBool>,
    pub tx: Sender<Event>,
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
            p.jobs.retain(|j| !j.cancel.load(Ordering::Relaxed));
            if p.jobs.len() == self.capacity {
                return Err("server busy: request queue is full".into());
            }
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
                if !job.cancel.load(Ordering::Relaxed) {
                    return Ok(job);
                }
            } else if p.closed {
                return Err(mpsc::RecvError);
            } else {
                p = self.0.ready.wait(p).unwrap();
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
        (Arc::new(Self { tx, capacity: 8192, draft: false, k: 0 }), rx)
    }

    /// Loads the model on a new engine thread and returns once it is ready to serve.
    pub fn start(cfg: EngineConfig) -> Result<Arc<Engine>> {
        let (tx, rx) = JobQueue::bounded(cfg.queue);
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(u32, bool)>>();
        let k = cfg.k;
        std::thread::Builder::new()
            .name("astral-engine".into())
            .spawn(move || {
                let mut s = match load(&cfg) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok((s.capacity(), s.spec_enabled())));
                run(&mut s, rx);
            })
            .map_err(|e| AstralError::Invalid(format!("engine thread: {e}")))?;
        let (capacity, draft) = ready_rx.recv().map_err(|_| AstralError::Invalid("engine thread died while loading".into()))??;
        Ok(Arc::new(Engine { tx, capacity, draft, k }))
    }

    /// Queues a request; `Err` when the queue is full (the caller answers 503).
    pub fn submit(&self, job: Job) -> std::result::Result<(), String> {
        self.tx.submit(job)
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
        let _ = job.tx.send(Event::Done { finish: "length" });
        return Ok(());
    }
    if job.cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    s.reset()?;
    s.set_sampling(job.sampling)?;
    let mut n = 0usize;
    // Emits one token; false when the request is over (stop token, length or a cancel).
    let mut emit = |t: u32| -> Option<&'static str> {
        if job.stop_ids.contains(&t) {
            return Some("stop");
        }
        if job.cancel.load(Ordering::Relaxed) || job.tx.send(Event::Token(t)).is_err() {
            return Some("cancelled");
        }
        n += 1;
        if n >= job.max_tokens {
            return Some("length");
        }
        None
    };
    let finish = if job.use_draft && s.spec_enabled() {
        let Some(first) = s.spec_begin_cancellable(&job.prompt, || job.cancel.load(Ordering::Relaxed))? else { return Ok(()) };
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
        let Some(mut t) = s.prefill_cancellable(&job.prompt, false, || job.cancel.load(Ordering::Relaxed))? else { return Ok(()) };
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
    if let Some(f) = finish
        && f != "cancelled"
    {
        let _ = job.tx.send(Event::Done { finish: f });
    }
    Ok(())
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
        Job { prompt: vec![token], max_tokens: 1, stop_ids: vec![], use_draft: false, sampling: None, cancel: Arc::new(AtomicBool::new(false)), tx: mpsc::channel().0 }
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
    fn dropping_engine_wakes_waiting_worker() {
        let (engine, reader) = Engine::test_engine();
        let worker = std::thread::spawn(move || reader.recv().is_err());
        drop(engine);
        assert!(worker.join().unwrap());
    }
}
