// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Q4-15: the engine thread for Qwen4. One session, with an optional DFlash2 draft, runs one request at a time:
//! a greedy request in speculative rounds (anchor and drafts verified in one launch, then committed) or in plain
//! steps, a sampled one in plain steps drawn on the host (Q4-21: from candidates found on the GPU by default, disable with ASTRAL_Q4_GPU_SAMPLE=0,
//! in speculative rounds with ASTRAL_Q4_SPEC_SAMPLE=1). The prefill asks for a cancel before every launch, and a
//! request ends at its first stop token: nothing runs after it.
//! KV-2 (`ASTRAL_Q4_SESSIONS=<n>`, with the KV pool): up to n requests run at once, taking turns launch by launch and round by round
//! ([`serve_turns`]), each on its own state; every one computes what it computes alone.

use crate::engine::{self, prefix_marks, Class, Engine, Event, Job, JobReceiver, Waiting, MARK};
use astral_core::{AstralError, Result};
use astral_gpu::{Context, Event as GpuEvent, Stream};
use astral_model::qwen4::draft::{Draw, Guess};
use astral_model::qwen4::draft_ref::DraftSpec;
use astral_model::qwen4::hostpark::{self, HostStore};
use astral_model::qwen4::session::{Chain, Checkpoint, Held, HostMove, HostParked, Parked, PrefillRun, PrefixCache, Session, Share, StateSlot, Weights, END_MARKS, SAMPLE_CAP};
use residency::{
    activate, admit, back_from_host, end_turns, grow_early, index, level, make_checkpoint_room, make_rows, move_along, open_turn, round_room, runs, set_aside, spaced, switch, write_ahead, HostTier,
    Kept, Park, Place, ROWS_AHEAD, ROWS_ROUND,
};
use serde_json::json;
use std::cell::Cell;
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod residency;

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    /// Release directory (weights and `tokenizer-compat/`).
    pub dir: PathBuf,
    /// DFlash2 draft directory; None: no draft.
    pub draft: Option<PathBuf>,
    /// Context capacity (positions), rounded up to the QSA block.
    pub ctx: u32,
    /// Tokens per prefill launch.
    pub tmax: usize,
    /// Requests waiting beyond the running one.
    pub queue: usize,
    /// LQ-R03: the Looped-Qwen4 checkpoint directory and its pass count (None: the checkpoint's `num_passes`); None: the
    /// trunk plan. Takes no draft and no `ASTRAL_Q4_REUSE` (checkpoints refuse a looped plan).
    pub looped: Option<(PathBuf, Option<u32>)>,
}

/// The session and the tokens one speculative round verifies (anchor and drafts; 1 without a draft).
struct Backend {
    s: Session,
    block: usize,
    /// Q4-18 (`ASTRAL_Q4_REUSE=1`, default off): the computed prefix kept between requests.
    pc: Option<PrefixCache>,
    /// Q4-21 (`ASTRAL_Q4_GPU_SAMPLE`, default on; `=0` disables): a sampled row's candidates found on the GPU (the same draws as on the host).
    gpu_sample: bool,
    /// Q4-21 (`ASTRAL_Q4_SPEC_SAMPLE=1`): sampled requests in speculative rounds (the draft's tokens accepted with the target's
    /// probability, a rejected one replaced from the rest: the target's distribution).
    spec_sample: bool,
    /// Q4-21 (`ASTRAL_Q4_SPEC_SAMPLE_LEAD=<n>`, default 4): plain steps before the speculative rounds of a sampled request, so that its
    /// first visible text (after the opening tokens a client does not show) is not held for a round (HX16).
    spec_lead: usize,
    /// `ASTRAL_Q4_DRAFT_TEMP=<r>` (default off, with ASTRAL_Q4_LAZY_DRAFT): a sampled request's drafts are drawn from the draft's own
    /// distribution at r times the request's temperature, and accepted so that the output keeps the target's distribution ([`judge_drawn`]).
    draft_temp: Option<f32>,
    /// Q4-23 (`ASTRAL_Q4_PARK=<MiB>`, with REUSE): other conversations' states parked on the device.
    park: Option<Park>,
    /// `ASTRAL_REQUEST_LOG_TOKENS=0`: the request log leaves out the generated token ids.
    log_tokens: bool,
    /// v3.0.453 (`ASTRAL_REQUEST_LOG_ROUNDS=1`, default off, lab only: the prompt is user content): the request log also records
    /// the prompt ids, the request's max_tokens and each speculative round ([`RoundRec`]).
    log_rounds: bool,
    /// v3.0.455 P0 (`ASTRAL_Q4_LOOKUP=<n>`, default off; `ASTRAL_Q4_LOOKUP_MIN=<k>`, default 1): a round's drafts from the prompt
    /// lookup ([`Lookup`]) in place of the draft's proposal when the last n tokens recur with at least k tokens after them.
    lookup: Option<(usize, usize)>,
    /// Q4-25: the prefix marks of the last [`KNOWN`] conversations (prompt and tokens held), published to the queue for the
    /// waiting jobs' costs.
    known: VecDeque<Vec<u64>>,
    /// KV-2 (`ASTRAL_Q4_SESSIONS`): several requests take turns; None: one runs at a time.
    turns: Option<Turns>,
    /// Reused host-side sampling buffers on the engine thread to avoid per-row heap allocations.
    sample_scratch: SampleScratch,
}

/// Reused host-side sampling buffers on the engine thread.
#[derive(Default)]
struct SampleScratch {
    cands: Vec<(u32, f32)>,
    weights: Vec<(u32, f64)>,
}

/// Q4-25: conversations whose prefix marks the queue sees.
const KNOWN: usize = 32;

impl Backend {
    /// Q4-25: `marks` of a conversation just held, the oldest ones forgotten past [`KNOWN`].
    fn remember(&mut self, marks: Vec<u64>) {
        if marks.is_empty() {
            return;
        }
        if self.known.len() == KNOWN {
            self.known.pop_front();
        }
        self.known.push_back(marks);
    }

    fn known(&self) -> HashSet<u64> {
        // Q4-26: and the shared prefixes'.
        let pool = self.park.iter().flat_map(|p| &p.pool).flat_map(|e| &e.marks);
        self.known.iter().flatten().chain(pool).copied().collect()
    }
}

/// Loads the model on a new engine thread and returns once it is ready to serve.
pub fn start(cfg: Qwen4Config) -> Result<Arc<Engine>> {
    Engine::start_with(
        cfg.queue,
        move || {
            let b = load(&cfg)?;
            let (capacity, draft, k) = (b.s.capacity, b.s.draft().is_some(), b.block - 1);
            Ok((b, capacity, draft, k))
        },
        |mut b, rx| {
            if b.turns.is_some() {
                return serve_turns(&mut b, &rx);
            }
            while let Ok(job) = wait_job(&mut b, &rx) {
                if let Some(job) = job {
                    run_job(&mut b, job, &rx);
                    after_job(&mut b, &rx);
                }
            }
        },
    )
}

/// The next job, or None after a wait without one (Q4-24: with a host tier the queue is polled each minute so that host memory goes
/// back while no request comes, each second while a host chunk is being taken or a copy is to be waited for). An error: the queue
/// is closed.
fn wait_job(b: &mut Backend, rx: &JobReceiver) -> std::result::Result<Option<Job>, std::sync::mpsc::RecvError> {
    let busy = b.park.as_ref().is_some_and(Park::busy);
    let job = rx.recv_timeout(Duration::from_secs(if busy { 1 } else { 60 }))?;
    if let (None, Some(p)) = (&job, b.park.as_mut()) {
        p.upkeep(false);
        p.tidy();
    }
    Ok(job)
}

fn load(cfg: &Qwen4Config) -> Result<Backend> {
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let t = Instant::now();
    let w = Weights::load(&ctx, &cfg.dir, |_| {})?;
    eprintln!("astral: loaded {:.2} GB of Qwen4 weights in {:.1} s (dense {}; experts {})", w.bytes as f64 / 1e9, t.elapsed().as_secs_f64(), w.dense, w.experts);
    let block = match &cfg.draft {
        Some(d) => {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("config.json"))?).map_err(|e| AstralError::Invalid(format!("draft config: {e}")))?;
            DraftSpec::from_value(&v)?.block
        }
        None => 1,
    };
    let capacity = cfg.ctx.next_multiple_of(w.spec.qsa.compress);
    let mut s = match &cfg.looped {
        None => Session::new(&ctx, w, capacity, cfg.tmax, block)?,
        Some((d, passes)) => {
            if cfg.draft.is_some() || std::env::var_os("ASTRAL_Q4_REUSE").is_some_and(|v| v == "1") {
                return Err(AstralError::Invalid("a looped plan takes no draft and no ASTRAL_Q4_REUSE".into()));
            }
            let lr = astral_model::qwen4::loop_ref::LoopRef::open(d)?;
            let t = passes.unwrap_or(lr.cfg.num_passes);
            let lw = astral_model::qwen4::session::LoopWeights::upload_with(&ctx, &lr, t, Default::default())?;
            eprintln!("astral: looped plan {} at {t} passes", d.display());
            Session::new_looped(&ctx, w, lw, capacity, cfg.tmax, block, astral_model::qwen4::memory::INDEXER_SCORE_BYTES)?
        }
    };
    // KV-1 (ASTRAL_Q4_KVPOOL=<MiB>, with PARK and HOST_PARK; ASTRAL_Q4_KVPOOL_STATES=<n>, default 6; _WARM=<n>, default 3): the
    // conversations' states share one pool of device memory (PARK then only turns parking on); at most n states at a time, _WARM of
    // them (beside the first) with their graphs captured at start.
    let num = |name: &str, default: usize| -> Result<usize> {
        match std::env::var(name).ok() {
            None => Ok(default),
            Some(x) => x.parse::<usize>().map_err(|_| AstralError::Invalid(format!("{name}={x}: a number"))),
        }
    };
    let kvpool = num("ASTRAL_Q4_KVPOOL", 0)?.saturating_mul(1 << 20);
    let (pool_states, pool_warm) = (num("ASTRAL_Q4_KVPOOL_STATES", 6)?, num("ASTRAL_Q4_KVPOOL_WARM", 3)?);
    if kvpool > 0
        && (num("ASTRAL_Q4_PARK", 0)? == 0
            || num("ASTRAL_Q4_HOST_PARK", 0)? == 0
            || num("ASTRAL_Q4_HOST_PARK_AHEAD", 0)? != 0
            || !(2..=8).contains(&pool_states)
            || pool_warm >= pool_states
            || cfg.looped.is_some())
    {
        return Err(AstralError::Invalid("ASTRAL_Q4_KVPOOL takes ASTRAL_Q4_PARK and ASTRAL_Q4_HOST_PARK, no HOST_PARK_AHEAD, the trunk plan, 2..=8 states and fewer warm ones".into()));
    }
    // KV-2 (ASTRAL_Q4_SESSIONS=<n>, 2..=4, default off, with KVPOOL and REUSE; ASTRAL_Q4_SESSIONS_SHARE=<percent>, default 65): up to n
    // requests take turns (ASTRAL_Q4_SESSIONS_MOVE=<MiB>, default 4: how much of a state is moved beside a round); while interactive and background ones both run, the interactive ones get that share of the time. Two
    // states more than running requests, so that a finished conversation can stay on the device.
    let (sessions, share, pace) = (num("ASTRAL_Q4_SESSIONS", 1)?, num("ASTRAL_Q4_SESSIONS_SHARE", 65)?, num("ASTRAL_Q4_SESSIONS_MOVE", 4)?.clamp(1, 256));
    if sessions > 1 && (kvpool == 0 || sessions > 4 || pool_states < sessions + 2 || !(50..=90).contains(&share) || !std::env::var_os("ASTRAL_Q4_REUSE").is_some_and(|v| v == "1")) {
        return Err(AstralError::Invalid("ASTRAL_Q4_SESSIONS takes 2..=4 with ASTRAL_Q4_KVPOOL (two states more than sessions) and ASTRAL_Q4_REUSE=1; _SHARE 50..=90".into()));
    }
    // KV-3 (ASTRAL_Q4_MERGE=<rows>, 2..=8, default off, with SESSIONS and ASTRAL_Q4_LAZY=1): the decoding requests' rounds go into one
    // verify of up to that many rows; ASTRAL_Q4_MERGE_SIDE=<n> (1..=3, default 2): how many background ones beside an interactive one.
    let (merge, side) = (num("ASTRAL_Q4_MERGE", 0)?, num("ASTRAL_Q4_MERGE_SIDE", 2)?);
    if merge > 0 && (sessions < 2 || !(2..=8).contains(&merge) || !(1..=3).contains(&side) || !std::env::var_os("ASTRAL_Q4_LAZY").is_some_and(|v| v == "1")) {
        return Err(AstralError::Invalid("ASTRAL_Q4_MERGE takes 2..=8 with ASTRAL_Q4_SESSIONS and ASTRAL_Q4_LAZY=1; _SIDE 1..=3".into()));
    }
    if let Some(d) = &cfg.draft {
        let bytes = s.attach_draft_with(d, kvpool == 0)?;
        eprintln!("astral: DFlash2 draft attached ({} MiB, block {block})", bytes >> 20);
    }
    if kvpool > 0 {
        s.enable_pool(kvpool, pool_states)?;
        let (ck, fixed) = s.pool_fixed();
        eprintln!("astral: KV pool of {} MiB shared by up to {pool_states} conversations' states (fixed part {} MiB, a checkpoint {} MiB)", s.pool_bytes().1 >> 20, fixed >> 20, ck >> 20);
    }
    // Q4-20: every graph shape captured before the first request (none without ASTRAL_Q4_GRAPH).
    let graphs = s.warm_graphs()?;
    if graphs > 0 {
        eprintln!("astral: {graphs} CUDA graphs captured");
    }
    if kvpool > 0 && pool_warm > 0 {
        let t0 = Instant::now();
        let bytes = s.warm_states(pool_warm)?;
        eprintln!("astral: {pool_warm} more states made and their graphs captured ({} MiB beside the pool, {:.1} s)", bytes >> 20, t0.elapsed().as_secs_f64());
    }
    // Warm-up, so that the first request finds every buffer (the verify snapshot too) allocated.
    let warm = [248045u32, 872, 198, 13048];
    let mut t = s.prefill_greedy(&warm)?;
    for _ in 0..4 {
        t = s.step_greedy(t)?;
    }
    s.reset()?;
    if s.draft().is_some() {
        let a = s.prefill_greedy(&warm)?;
        let mut step = vec![a];
        step.extend(s.propose(a, None)?);
        s.verify_greedy(&step)?;
        s.commit(0)?;
        s.reset()?;
    }
    // Q4-21 (ASTRAL_Q4_REUSE_CK=<tokens>, with REUSE): host checkpoints every so many prompt positions, a multiple of tmax so
    // that a prefill split at them takes the launches of an unsplit one.
    let every = match std::env::var("ASTRAL_Q4_REUSE_CK").ok() {
        None => 0,
        Some(v) => v.parse::<usize>().ok().filter(|&e| e % cfg.tmax == 0).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_CK={v}: a multiple of tmax {}", cfg.tmax)))?,
    };
    // Q4-21 (ASTRAL_Q4_REUSE_TAIL=<n>, with REUSE_CK; audit F5): also a host mark at each of the last n prompt ends.
    let tails = match std::env::var("ASTRAL_Q4_REUSE_TAIL").ok() {
        None => 0,
        Some(v) => v.parse::<usize>().ok().filter(|&n| n <= 8 && (n == 0 || every > 0)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_TAIL={v}: 0..=8, with ASTRAL_Q4_REUSE_CK")))?,
    };
    // Q4-21 (ASTRAL_Q4_REUSE_END=<tokens>, with REUSE_CK): also a host mark at the last launch boundary at least so many
    // tokens before each prompt's end (the newest END_MARKS kept).
    // Q4-21 (ASTRAL_Q4_REUSE_END_IN=1): a long prefill's end mark exactly REUSE_END tokens before the end, inside a launch.
    let flag_in = std::env::var_os("ASTRAL_Q4_REUSE_END_IN").is_some_and(|v| v == "1");
    // Q4-21 (ASTRAL_Q4_REUSE_END_IN_MIN=<tokens>): only prefills of at least so many tokens (the split costs about a launch).
    let in_min = match std::env::var("ASTRAL_Q4_REUSE_END_IN_MIN").ok() {
        None => 0,
        Some(v) => v.parse::<usize>().map_err(|_| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_END_IN_MIN={v}: tokens")))?,
    };
    let end = match std::env::var("ASTRAL_Q4_REUSE_END").ok() {
        None => 0,
        Some(v) => v.parse::<usize>().ok().filter(|&n| n == 0 || every > 0).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_END={v}: tokens, with ASTRAL_Q4_REUSE_CK")))?,
    };
    let mut pc = std::env::var_os("ASTRAL_Q4_REUSE")
        .is_some_and(|v| v == "1")
        .then(|| PrefixCache::with_marks(every, cfg.tmax).with_tails(tails).with_end(end).with_end_inner(flag_in).with_end_inner_min(in_min).with_cap(sessions > 1));
    if let Some(pc) = pc.as_mut()
        && every > 0
    {
        // Page-locked blocks for every mark a full context takes, allocated before the first request.
        let ends = if end > 0 { END_MARKS } else { 0 };
        let n = (s.capacity as usize - 1) / every + tails + ends;
        pc.reserve(&mut s, n)?;
        s.reset()?;
        eprintln!("astral: {n} host checkpoint blocks reserved (every {every} positions, {tails} at prompt ends, {ends} at {end} before them)");
    }
    let flag = |k: &str| std::env::var_os(k).is_some_and(|v| v == "1");
    // Q4-21 (ASTRAL_Q4_PLE_WARM=1; P-E): the embedding and PLE tables read into the page cache before the first request (their
    // rows are read from the files at every prefill; rows the cache lost to the load were disk reads in the first requests).
    if flag("ASTRAL_Q4_PLE_WARM") {
        let t0 = std::time::Instant::now();
        let n = s.warm_host_tables(4)?;
        eprintln!("astral: embedding and PLE tables read ({:.2} GiB in {:.1} s)", n as f64 / f64::from(1u32 << 30), t0.elapsed().as_secs_f64());
    }
    // ASTRAL_Q4_ROW_MAP=1 (default off): the same tables mapped, for the few rows of a decode round.
    if flag("ASTRAL_Q4_ROW_MAP") {
        let t0 = std::time::Instant::now();
        let ok = s.map_host_tables()?;
        eprintln!("astral: embedding and PLE tables mapped in {:.1} s{}", t0.elapsed().as_secs_f64(), if ok { "" } else { " (their pages not ahead)" });
    }
    // Q4-24 (ASTRAL_Q4_DROP_LOAD_CACHE=1): the page cache of the files read only at load (their weights are on the device now: the
    // model's shards outside the host tables, the GGUF experts, the overlay, the draft) goes back to free memory, which the host
    // tier takes its chunks from; the host tables' ranges stay cached. The next start reads those files from disk again.
    if flag("ASTRAL_Q4_DROP_LOAD_CACHE") {
        let t0 = std::time::Instant::now();
        let keep = s.host_table_ranges();
        let mut roots: Vec<PathBuf> = vec![cfg.dir.clone()];
        roots.extend(cfg.draft.iter().cloned());
        roots.extend(std::env::var_os("ASTRAL_Q4_OVERLAY").map(PathBuf::from));
        let gguf_dir = std::env::var_os("ASTRAL_Q4_EXPERTS_GGUF").and_then(|g| PathBuf::from(g).parent().map(PathBuf::from));
        let list = |d: &PathBuf| -> Vec<PathBuf> {
            if d.is_file() {
                return vec![d.clone()];
            }
            std::fs::read_dir(d).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect()).unwrap_or_default()
        };
        let mut files: Vec<PathBuf> = roots.iter().flat_map(list).collect();
        if let Some(g) = &gguf_dir {
            files.extend(list(g).into_iter().filter(|p| p.extension().is_some_and(|x| x == "gguf")));
        }
        let (mut bytes, mut n) = (0u64, 0usize);
        for f in &files {
            let k: Vec<(u64, u64)> = keep.iter().filter(|r| &r.0 == f).map(|r| (r.1, r.2)).collect();
            match hostpark::drop_file_cache(f, &k) {
                Ok(b) => {
                    bytes += b;
                    n += 1;
                }
                Err(e) => eprintln!("astral: page cache of {} not dropped ({e})", f.display()),
            }
        }
        eprintln!(
            "astral: page cache of {n} files read only at load dropped ({:.2} GiB advised, {} host table ranges kept, {:.1} s)",
            bytes as f64 / f64::from(1u32 << 30),
            keep.len(),
            t0.elapsed().as_secs_f64()
        );
    }
    let spec_lead = match std::env::var("ASTRAL_Q4_SPEC_SAMPLE_LEAD").ok() {
        None => 4,
        Some(v) => v.parse::<usize>().ok().filter(|&n| n <= 64).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_SPEC_SAMPLE_LEAD={v}: 0..=64")))?,
    };
    // Q4-23 (ASTRAL_Q4_PARK=<MiB>, with REUSE; ASTRAL_Q4_PARK_MIN=<tokens>): parked conversations on the device.
    let park = match std::env::var("ASTRAL_Q4_PARK").ok() {
        None => None,
        Some(v) => {
            let mib = v.parse::<usize>().map_err(|_| AstralError::Invalid(format!("ASTRAL_Q4_PARK={v}: MiB")))?;
            if pc.is_none() {
                return Err(AstralError::Invalid("ASTRAL_Q4_PARK takes ASTRAL_Q4_REUSE=1".into()));
            }
            let min = match std::env::var("ASTRAL_Q4_PARK_MIN").ok() {
                None => 8192,
                Some(m) => m.parse::<usize>().ok().filter(|&m| m > 0).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_PARK_MIN={m}: tokens")))?,
            };
            eprintln!("astral: parking up to {mib} MiB of conversations (those that leave at least {min} tokens)");
            (mib > 0).then(|| Park {
                lanes: Vec::new(),
                budget: if kvpool > 0 { kvpool } else { mib << 20 },
                min,
                clock: 0,
                ver: 0,
                host: None,
                moves: (0, 0),
                split_ms: (0.0, 0.0),
                retiring: Vec::new(),
                pool: Vec::new(),
                pool_max: 0,
                pool_min: 1024,
                pool_first: false,
                pooled: kvpool > 0,
                bg: false,
                copies: Vec::new(),
                out: None,
            })
        }
    };
    // Q4-24 (ASTRAL_Q4_HOST_PARK=<MiB>, with PARK; ASTRAL_Q4_HOST_PARK_FLOOR=<MiB>, ASTRAL_Q4_HOST_PARK_IDLE / _TTL=<s>): parked
    // conversations in page-locked host memory below the device ones, taken as needed.
    let mut park = park;
    if let Ok(v) = std::env::var("ASTRAL_Q4_HOST_PARK") {
        let mib = v.parse::<usize>().map_err(|_| AstralError::Invalid(format!("ASTRAL_Q4_HOST_PARK={v}: MiB")))?;
        let num = |name: &str, default: usize| -> Result<usize> {
            match std::env::var(name).ok() {
                None => Ok(default),
                Some(x) => x.parse::<usize>().map_err(|_| AstralError::Invalid(format!("{name}={x}: a number"))),
            }
        };
        let (floor, idle, ttl) = (num("ASTRAL_Q4_HOST_PARK_FLOOR", 4096)?, num("ASTRAL_Q4_HOST_PARK_IDLE", 600)?, num("ASTRAL_Q4_HOST_PARK_TTL", 7200)?);
        if mib > 0 {
            let Some(p) = park.as_mut() else { return Err(AstralError::Invalid("ASTRAL_Q4_HOST_PARK takes ASTRAL_Q4_PARK".into())) };
            // Chunks are taken only from free memory (MemFree above the floor): the embedding and PLE tables (about 20 GiB) are read
            // through the page cache at every launch, and a chunk taken by evicting page cache evicts them too (v3.0.460). Under
            // real shortage (MemAvailable, which counts their cache, under the floor plus them) host-parked conversations go.
            let tables = usize::try_from(s.host_table_bytes()).unwrap_or(usize::MAX);
            let ahead = flag("ASTRAL_Q4_HOST_PARK_AHEAD");
            p.host = Some(HostTier {
                hs: HostStore::new(&ctx, mib << 20, floor << 20),
                copy: Stream::new(&ctx)?,
                back: Stream::new(&ctx)?,
                ctx: ctx.clone(),
                idle: Duration::from_secs(idle as u64),
                ttl: Duration::from_secs(ttl as u64),
                press: (floor << 20).saturating_add(tables),
                ahead,
            });
            eprintln!(
                "astral: host tier for parked conversations up to {mib} MiB, taken as needed from free memory (kept above {floor} MiB free; shrunk below {floor} MiB available besides {} MiB of host tables; {}; empty chunks back after {idle} s, unused conversations dropped after {ttl} s)",
                tables >> 20,
                if ahead { "copies written after each request" } else { "copies made on demotion" }
            );
        }
    }
    // Q4-26 (ASTRAL_Q4_PREFIX_POOL=<n>, with the host tier; ASTRAL_Q4_PREFIX_MIN=<tokens>): shared prefixes.
    if let Ok(v) = std::env::var("ASTRAL_Q4_PREFIX_POOL") {
        let n = v.parse::<usize>().map_err(|_| AstralError::Invalid(format!("ASTRAL_Q4_PREFIX_POOL={v}: prefixes")))?;
        if n > 0 {
            let Some(p) = park.as_mut().filter(|p| p.host.is_some()) else { return Err(AstralError::Invalid("ASTRAL_Q4_PREFIX_POOL takes ASTRAL_Q4_HOST_PARK".into())) };
            if let Ok(m) = std::env::var("ASTRAL_Q4_PREFIX_MIN") {
                p.pool_min = m.parse::<usize>().ok().filter(|&m| m > 0).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_PREFIX_MIN={m}: tokens")))?;
            }
            p.pool_max = n;
            p.pool_first = flag("ASTRAL_Q4_PREFIX_FIRST");
            eprintln!("astral: shared prefix pool: up to {n} prefixes (a prompt's leading system turns, at least {} tokens) on the host tier", p.pool_min);
            if p.pool_first {
                eprintln!("astral: shared prefixes: the first of two ends close together is stored");
            }
        }
    }
    let log_tokens = !std::env::var_os("ASTRAL_REQUEST_LOG_TOKENS").is_some_and(|v| v == "0");
    let log_rounds = flag("ASTRAL_REQUEST_LOG_ROUNDS");
    if log_rounds {
        eprintln!("astral: the request log records prompts and speculative rounds (ASTRAL_REQUEST_LOG_ROUNDS=1, lab only)");
    }
    let lookup = match std::env::var("ASTRAL_Q4_LOOKUP").ok() {
        None => None,
        Some(v) => {
            let n = v.parse::<usize>().ok().filter(|n| (2..=64).contains(n)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_LOOKUP={v}: 2..=64 tokens")))?;
            if s.draft().is_none() || block < 2 {
                return Err(AstralError::Invalid("ASTRAL_Q4_LOOKUP takes a draft (its rounds verify the proposals)".into()));
            }
            let min = match std::env::var("ASTRAL_Q4_LOOKUP_MIN").ok() {
                None => 1,
                Some(m) => m.parse::<usize>().ok().filter(|m| (1..block).contains(m)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_LOOKUP_MIN={m}: 1..={}", block - 1)))?,
            };
            eprintln!("astral: prompt lookup in place of the draft's proposal (the last {n} tokens recurring, {min}..={} tokens after them)", block - 1);
            Some((n, min))
        }
    };
    let draft_temp = match std::env::var("ASTRAL_Q4_DRAFT_TEMP").ok() {
        None => None,
        Some(v) => {
            let r = v.parse::<f32>().ok().filter(|r| (0.05..=2.0).contains(r)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_DRAFT_TEMP={v}: 0.05..=2.0")))?;
            if !s.proposes_shares() {
                return Err(AstralError::Invalid("ASTRAL_Q4_DRAFT_TEMP takes ASTRAL_Q4_LAZY_DRAFT".into()));
            }
            eprintln!("astral: a sampled request's drafts are drawn at {r} times its temperature");
            Some(r)
        }
    };
    let turns = (sessions > 1).then(|| Turns {
        max: sessions,
        share: share as f64 / 100.0,
        vt: [0.0; 2],
        ids: 0,
        short: Cell::new(false),
        at_once: false,
        pace,
        last: None,
        merge: if s.merges() { merge } else { 0 },
        side,
    });
    if merge > 0 {
        eprintln!(
            "astral: decode rounds of several requests in one verify: {}",
            if s.merges() { format!("up to {merge} rows, {side} background ones beside an interactive one") } else { "not with these settings".into() }
        );
    }
    if turns.is_some() {
        eprintln!("astral: up to {sessions} requests take turns (at most {} of them background; interactive ones get {share}% of the time beside those)", sessions - 1);
    }
    Ok(Backend {
        s,
        block,
        pc,
        gpu_sample: !std::env::var_os("ASTRAL_Q4_GPU_SAMPLE").is_some_and(|v| v == "0"),
        spec_sample: flag("ASTRAL_Q4_SPEC_SAMPLE"),
        spec_lead,
        draft_temp,
        park,
        log_tokens,
        log_rounds,
        lookup,
        known: VecDeque::new(),
        turns,
        sample_scratch: SampleScratch::default(),
    })
}

/// What a request did, for its receipt.
#[derive(Default)]
struct Stats {
    mode: &'static str,
    prefill_ms: f64,
    decode_ms: f64,
    rounds: usize,
    accepted: usize,
    emitted: usize,
    /// The tokens sent, for the receipt (G3 compares them with the CLI).
    tokens: Vec<u32>,
    /// Q4-18: the prefix path ("continue", "rewind", "cold"; empty without reuse) and the prompt tokens it skipped.
    reuse: &'static str,
    reused: usize,
    /// Q4-21 (ASTRAL_Q4_REUSE_CK): the host checkpoints held after the request and their bytes.
    marks: (usize, usize),
    /// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): sampled rows read whole (no span held between top_k and the device's candidate cap).
    sample_full_rows: usize,
    /// Q4-21 (P-E): when the worker took the job; the prefix lookup (a rewind's restore included) and the first token sent, in ms
    /// from then.
    t_start: Option<Instant>,
    begin_ms: f64,
    first_ms: f64,
    /// Q4-23 (ASTRAL_Q4_PARK): what the request's switch did, its time, and the parked conversations and their bytes after it.
    park: &'static str,
    park_ms: f64,
    /// KV-1: the time to map the prompt's rows (demotions for them included).
    grow_ms: f64,
    lanes: (usize, usize),
    /// Q4-24 (ASTRAL_Q4_HOST_PARK): host-parked conversations, host bytes in use and taken after the switch; lanes it moved to the host
    /// and dropped.
    host: (usize, usize, usize),
    moves: (usize, usize),
    /// Q4-24: the switch's demotion and host restore milliseconds ([`Park::split_ms`]).
    split_ms: (f64, f64),
    /// Q4-24 diagnostics: the request's host table reads (calls, total ms, longest ms) and the bytes the process read from storage
    /// during it (`read_bytes` of /proc/self/io; None where unreadable).
    host_rows: (u64, f64, f64),
    io_read: Option<u64>,
    /// v3.0.453 (ASTRAL_REQUEST_LOG_ROUNDS): the request's speculative rounds; None when the log does not record them.
    round_log: Option<Vec<RoundRec>>,
    /// v3.0.455 (ASTRAL_Q4_LOOKUP): the rounds whose drafts came from the prompt lookup, and how many of those the target accepted.
    lookups: usize,
    lookup_accepted: usize,
    /// Q4-26 (ASTRAL_Q4_PREFIX_POOL): what the prefill did at the prompt's anchor ("stored", "split" when the pool held it or had no
    /// room; empty when it started past it), the store's ms, and the shared prefixes after the request.
    pool: &'static str,
    pool_ms: f64,
    pool_n: usize,
    /// v3.0.465 (thinking budget): the model's tokens it may still send in the open reasoning (None once closed, or without a
    /// budget), those it sent there, and whether the budget closed it.
    think_left: Option<usize>,
    think_tokens: usize,
    think_forced: bool,
    /// KV-2: the most requests running beside it (itself included), its own prefill and decode milliseconds, its turns, and how often
    /// and how long (ms) it waited on the host for room.
    sessions: usize,
    own_ms: (f64, f64),
    turns: usize,
    suspends: (usize, f64),
    /// KV-2: decode rounds and their milliseconds while a state was on its way to or from the host, and otherwise; and the longest time
    /// (ms) between two turns.
    moving: [(usize, f64); 2],
    now_moving: bool,
    between_ms: f64,
    /// KV-3: its rounds in merged verifies, those verifies' conversations with rows and rows in all, and its drafts left out for room.
    merged: (usize, usize, usize, usize),
    /// KV-3: how often its drafts were right in the last merged rounds.
    right: Option<f32>,
}

/// v3.0.453: one speculative round for the lab request log: the committed position before it, the drafts, how many of them the
/// target accepted and how many the session kept, and the host time of the propose and of the verify, emit and commit (µs).
/// v3.0.455: and whether the drafts came from the prompt lookup (the propose time is then the lookup's).
struct RoundRec {
    c0: u64,
    drafts: Vec<u32>,
    acc: usize,
    kept: usize,
    propose_us: u64,
    verify_us: u64,
    lookup: bool,
    /// KV-2: a state was on its way to or from the host.
    moving: bool,
}

/// The request log's `round_log`: one `[c0, drafts, accepted, kept, propose_us, verify_us, lookup (0/1)]` array per round (KV-2: and a
/// 1 more when a state was on its way to or from the host).
fn round_log_json(log: &[RoundRec]) -> serde_json::Value {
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
fn log_round(st: &mut Stats, c0: u64, drafts: Vec<u32>, acc: usize, kept: usize, lookup: bool, tp: Option<Instant>, tv: Option<Instant>) {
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

/// v3.0.455 P0 (ASTRAL_Q4_LOOKUP): prompt lookup. At a round's anchor (the last token of the prompt and the tokens sent), the
/// most recent earlier occurrence of the last `n` tokens proposes the tokens that followed it, at most `cap` (the draft's block
/// less one: the rows one verify takes) and none when fewer than `min`. The round verifies them in place of the draft's proposal;
/// the draft's context still takes every committed token (`Session::commit`), and a proposal is a one-point draft like the
/// draft's, so greedy and sampled rounds keep the target's output. The n-grams sit in an open-addressing table (latest
/// position per n-gram hash, a hit checked against the tokens), filled as the anchor moves.
struct Lookup {
    n: usize,
    min: usize,
    cap: usize,
    /// The prompt's length; `seq` holds the prompt and the tokens sent so far.
    p0: usize,
    seq: Vec<u32>,
    /// n-gram hashes (0: an empty slot) and their latest start; at most half the slots are used.
    keys: Vec<u64>,
    vals: Vec<usize>,
    used: usize,
    /// The n-grams starting before `built` are in the table.
    built: usize,
}

impl Lookup {
    /// `limit`: the most tokens the request's prompt and output can hold (the table takes twice as many slots).
    fn new(n: usize, min: usize, cap: usize, prompt: &[u32], limit: usize) -> Lookup {
        let slots = (2 * limit.max(prompt.len())).next_power_of_two().max(1024);
        Lookup { n, min, cap, p0: prompt.len(), seq: prompt.to_vec(), keys: vec![0; slots], vals: vec![0; slots], used: 0, built: 0 }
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

    fn insert(&mut self, at: usize) {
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

    fn find(&self, h: u64) -> Option<usize> {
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
    fn propose(&mut self, out: &[u32]) -> Option<Vec<u32>> {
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

/// Q4-24 diagnostics: `read_bytes` of /proc/self/io (what the process has read from storage, page cache hits not counted).
fn io_read_bytes() -> Option<u64> {
    let t = std::fs::read_to_string("/proc/self/io").ok()?;
    t.lines().find_map(|l| l.strip_prefix("read_bytes:"))?.trim().parse().ok()
}

/// Q4-24: after a request (its answer sent): host copies of the newly device-parked states, then the host tier's upkeep. Q4-25: and
/// the conversations now held, for the waiting jobs' costs.
fn after_job(b: &mut Backend, rx: &JobReceiver) {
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

/// A request the engine runs: its prefill, then its decode, one launch or one round at a time ([`advance`]).
struct Active {
    job: Job,
    st: Stats,
    ph: Phase,
    io0: Option<u64>,
    /// Whether the state was made its own ([`begin`] got that far).
    began: bool,
    /// KV-2: which of the running requests it is, where its state is, and its share of the turns ([`Turns`]).
    id: u64,
    place: Place,
    vt: f64,
    /// KV-2: since when it waits on the host.
    since: Option<Instant>,
    /// KV-2: its prefill is set up; else ([`come`]) that waits for its state to arrive ([`open_turn`]).
    opened: bool,
}

enum Phase {
    Prefill(Prefill),
    Decode(Decode),
}

/// What a round needs of the engine's settings.
#[derive(Clone, Copy)]
struct Knobs {
    block: u64,
    gpu_sample: bool,
    spec_sample: bool,
    spec_lead: usize,
    draft_temp: Option<f32>,
    lookup: Option<(usize, usize)>,
}

impl Active {
    fn new(b: &Backend, job: Job) -> Self {
        let st = Stats {
            t_start: Some(Instant::now()),
            round_log: b.log_rounds.then(Vec::new),
            think_left: job.think.as_ref().map(|t| t.budget),
            mode: if job.sampling.is_some() { "plain-sampled" } else { "" },
            ..Stats::default()
        };
        // Q4-24 diagnostics: the host table reads and the bytes the process read from storage during the request.
        astral_model::qwen4::session::take_host_rows();
        let ph = Phase::Prefill(Prefill::new(b.park.as_ref(), &job, 0));
        Active { job, st, ph, io0: io_read_bytes(), began: false, id: 0, place: Place::Here, vt: 0.0, since: None, opened: true }
    }
}

/// Whether `job` is over before it starts (nothing to compute, or its client left).
fn over_already(b: &Backend, job: &Job) -> bool {
    if job.prompt.is_empty() || job.max_tokens == 0 {
        trace_end(b, job, "length", &Stats::default(), 0);
        let _ = job.tx.send(Event::Done { finish: "length", cached: 0 });
        return true;
    }
    job.cancelled_in_queue()
}

fn trace_end(b: &Backend, job: &Job, finish: &str, st: &Stats, committed: u64) {
    if let Some(trace) = &job.trace {
        let mut v = json!({
            "phase": "worker", "finish": finish, "committed_end": committed, "worker_enqueued_tokens": st.emitted,
            "mode": st.mode, "prompt_tokens": job.prompt.len(), "prefill_ms": st.prefill_ms, "decode_ms": st.decode_ms,
            "rounds": st.rounds, "accepted": st.accepted, "tokens": if b.log_tokens { json!(st.tokens) } else { serde_json::Value::Null }, "reuse": st.reuse, "reused_tokens": st.reused, "marks": st.marks, "sample_full_rows": st.sample_full_rows,
            "class": job.class.name(), "yields": job.yields, "begin_ms": st.begin_ms, "first_ms": st.first_ms, "park": st.park, "park_ms": st.park_ms, "parked": st.lanes, "host_parked": st.host, "park_moves": st.moves, "park_split_ms": st.split_ms, "grow_ms": st.grow_ms, "host_rows": st.host_rows, "io_read_bytes": st.io_read,
            "anchors": job.anchors, "pool": st.pool, "pool_ms": st.pool_ms, "pool_entries": st.pool_n,
        });
        if b.lookup.is_some() {
            v["lookup_rounds"] = json!(st.lookups);
            v["lookup_accepted"] = json!(st.lookup_accepted);
        }
        if let Some(b) = &job.think {
            v["think_budget"] = json!(b.budget);
            v["think_tokens"] = json!(st.think_tokens);
            v["think_forced"] = json!(st.think_forced);
        }
        if b.turns.is_some() {
            v["sessions"] = json!(st.sessions);
            v["own_ms"] = json!([st.own_ms.0, st.own_ms.1]);
            v["turns"] = json!(st.turns);
            v["aside"] = json!([st.suspends.0, st.suspends.1]);
            v["moving"] = json!([st.moving[0].0, st.moving[0].1, st.moving[1].0, st.moving[1].1]);
            v["between_ms"] = json!(st.between_ms);
            if b.turns.as_ref().is_some_and(|t| t.merge > 0) {
                v["merged"] = json!([st.merged.0, st.merged.1, st.merged.2, st.merged.3]);
            }
        }
        if b.log_rounds {
            v["prompt"] = json!(job.prompt);
            v["max_tokens"] = json!(job.max_tokens);
            v["round_log"] = st.round_log.as_deref().map_or(serde_json::Value::Null, round_log_json);
        }
        trace.record("request_end", v);
    }
}

/// Makes the session's state the one `a`'s prefill continues (a parked conversation's, a shared prefix, or an empty one).
fn begin(b: &mut Backend, a: &mut Active) -> Result<()> {
    let (job, st) = (&a.job, &mut a.st);
    let start = match b.pc.as_mut() {
        Some(pc) => {
            if let Some(park) = b.park.as_mut() {
                let t = Instant::now();
                st.park = switch(&mut b.s, pc, park, &job.prompt)?;
                st.park_ms = t.elapsed().as_secs_f64() * 1e3;
                (st.lanes, st.host) = park.stats();
                st.moves = park.moves;
                st.split_ms = park.split_ms;
                park.bg = job.class == Class::Background;
            }
            let (n, how) = pc.begin(&mut b.s, &job.prompt)?;
            if let Some(park) = b.park.as_mut().filter(|p| p.pooled) {
                let t = Instant::now();
                park.grow(&mut b.s, job.prompt.len() + ROWS_AHEAD)?;
                st.grow_ms = t.elapsed().as_secs_f64() * 1e3;
                ((st.lanes, st.host), st.moves) = (park.stats(), park.moves);
            }
            (st.reuse, st.reused) = (how, n);
            st.begin_ms = st.t_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            n
        }
        None => {
            b.s.reset()?;
            0
        }
    };
    a.began = true;
    a.ph = Phase::Prefill(Prefill::new(b.park.as_ref(), &a.job, start));
    Ok(())
}

/// One launch of `a`'s prefill or one round of its decode, on the session's state (its own); Some(finish) when it is over. Before a
/// prefill launch `gate` is asked with the prompt tokens left: true ends the request there ("cancelled").
fn advance(b: &mut Backend, a: &mut Active, gate: &dyn Fn(&Job, usize) -> bool) -> Result<Option<&'static str>> {
    let k = Knobs { block: b.block as u64, gpu_sample: b.gpu_sample, spec_sample: b.spec_sample, spec_lead: b.spec_lead, draft_temp: b.draft_temp, lookup: b.lookup };
    let (job, st) = (&a.job, &mut a.st);
    let fin = match &mut a.ph {
        Phase::Prefill(p) => match p.launch(&mut b.s, &mut b.pc, &mut b.park, job, st, gate)? {
            Launched::More => return Ok(None),
            Launched::Stopped => return Ok(Some("cancelled")),
            Launched::Done => {
                let d = Decode::start(&mut b.s, &mut b.pc, &mut b.sample_scratch, job, st, k, p.t0)?;
                let r = (d.fin, d.td);
                a.ph = Phase::Decode(d);
                r
            }
        },
        Phase::Decode(d) => {
            d.round(&mut b.s, &mut b.park, &mut b.sample_scratch, job, st, k)?;
            (d.fin, d.td)
        }
    };
    if fin.0.is_some() {
        st.decode_ms = fin.1.elapsed().as_secs_f64() * 1e3;
    }
    Ok(fin.0)
}

/// Ends `a`, whose state the session holds: what the cache keeps of it, its receipt, and the last event to its client.
fn finish(b: &mut Backend, a: &mut Active, result: Result<&'static str>) {
    let (job, st) = (&a.job, &mut a.st);
    if let Some(pc) = b.pc.as_mut() {
        match &result {
            Ok(f) if *f != "cancelled" => pc.finished(&b.s, &job.prompt, &st.tokens),
            _ => pc.forget(),
        }
        st.marks = pc.marks();
    }
    st.host_rows = astral_model::qwen4::session::take_host_rows();
    st.pool_n = b.park.as_ref().map_or(0, |p| p.pool.len());
    st.io_read = a.io0.zip(io_read_bytes()).map(|(a, z)| z.saturating_sub(a));
    trace_end(b, job, result.as_ref().ok().copied().unwrap_or("error"), st, if a.began { b.s.committed() } else { 0 });
    match result {
        Err(e) => {
            let _ = job.tx.send(Event::Error(e.to_string()));
        }
        Ok("cancelled") => {}
        Ok(finish) => {
            let _ = job.tx.send(Event::Done { finish, cached: st.reused });
            // Q4-25: the conversation the state now holds, for the waiting jobs' costs.
            let mut held = job.prompt.clone();
            held.extend_from_slice(&st.tokens);
            held.truncate(b.s.committed() as usize);
            b.remember(prefix_marks(&held));
        }
    }
}

/// Runs `job` to its end; when it gives way to a waiting one (Q4-25, [`JobReceiver::should_yield`]) before its prefill ended, the
/// state holds the part of its prompt computed and the job goes back to the queue.
fn run_job(b: &mut Backend, job: Job, rx: &JobReceiver) {
    if over_already(b, &job) {
        return;
    }
    // Q4-25: asked before each prefill launch with the prompt tokens left; true (the job gives way) is remembered.
    let yielded = Cell::new(false);
    let gate = |job: &Job, left: usize| {
        let y = rx.should_yield(job, left);
        yielded.set(y);
        y
    };
    let mut a = Active::new(b, job);
    let result = begin(b, &mut a).and_then(|()| loop {
        if let Some(f) = advance(b, &mut a, &gate)? {
            return Ok(f);
        }
    });
    if yielded.get() && matches!(result, Ok("cancelled")) && !a.job.cancel.load(Ordering::Relaxed) {
        // Q4-25: the state holds the prompt's first `held` tokens; kept as that conversation's history, so that the switch of
        // the next request parks it and this job, back from the queue, continues it.
        let (job, st) = (a.job, a.st);
        let held = b.s.committed() as usize;
        if let Some(pc) = b.pc.as_mut() {
            if held <= job.prompt.len() {
                pc.finished(&b.s, &job.prompt[..held], &[]);
            } else {
                pc.forget();
            }
        }
        b.remember(job.marks[..(held / MARK).min(job.marks.len())].to_vec());
        if let Some(trace) = &job.trace {
            trace.record(
                "request_yield",
                json!({
                    "held": held, "prompt_tokens": job.prompt.len(), "yields": job.yields + 1, "class": job.class.name(),
                    "ms": st.t_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3), "park": st.park, "park_ms": st.park_ms, "reuse": st.reuse, "reused_tokens": st.reused,
                }),
            );
        }
        rx.requeue(job);
        return;
    }
    finish(b, &mut a, result);
}

/// KV-2: whose turn it is among the running requests. Time is shared by class first (interactive `share`, background the rest, while both
/// have one that can run), then evenly within a class, a prefill counting half (its launch is some forty rounds long, and until its
/// end its client sees nothing).
struct Turns {
    max: usize,
    share: f64,
    /// Time each class used over its share (interactive, background).
    vt: [f64; 2],
    ids: u64,
    /// A background request waits for lanes that have no host copy yet ([`write_ahead`]); and none can be written between the turns, so
    /// that they are copied at once.
    short: Cell<bool>,
    at_once: bool,
    /// MiB of the moves queued for a round of 8 ms (`ASTRAL_Q4_SESSIONS_MOVE`).
    pace: usize,
    /// When the last turn ended.
    last: Option<Instant>,
    /// KV-3: the rows of a merged verify (0: rounds are not merged), and the background requests in one beside an interactive one.
    merge: usize,
    side: usize,
}

/// KV-2: a running request to choose from: its class, the time it used over its weight, and in its prefill the prompt tokens left and how
/// long ago it was queued.
struct Turn {
    class: Class,
    vt: f64,
    prefill: Option<(usize, Duration)>,
}

impl Turns {
    /// The index in `t` of the next one to run. One prefill per class goes on at a time, the one the queue's rule picks.
    fn next(&mut self, t: &[Turn]) -> Option<usize> {
        let has = |c: Class| t.iter().any(|x| x.class == c);
        let class = match (has(Class::Interactive), has(Class::Background)) {
            (true, true) if self.vt[0] <= self.vt[1] => Class::Interactive,
            (_, true) => Class::Background,
            (true, false) => Class::Interactive,
            (false, false) => return None,
        };
        // A class with nothing to run saves up no time.
        if !has(Class::Interactive) {
            self.vt[0] = self.vt[0].max(self.vt[1]);
        }
        if !has(Class::Background) {
            self.vt[1] = self.vt[1].max(self.vt[0]);
        }
        let of = |prefill: bool| t.iter().enumerate().filter(move |(_, x)| x.class == class && x.prefill.is_some() == prefill);
        let (at, w): (Vec<usize>, Vec<Waiting>) = of(true).filter_map(|(i, x)| x.prefill.map(|(cost, waited)| (i, Waiting { class, cost, waited }))).unzip();
        let first = engine::pick(&w).map(|k| at[k]);
        first.into_iter().chain(of(false).map(|(i, _)| i)).min_by(|&a, &b| t[a].vt.total_cmp(&t[b].vt))
    }

    /// Counts `ms` of one of `class`; returns what its own time grows by.
    fn charge(&mut self, class: Class, prefill: bool, ms: f64) -> f64 {
        match class {
            Class::Interactive => self.vt[0] += ms / self.share,
            Class::Background => self.vt[1] += ms / (1.0 - self.share),
        }
        if prefill {
            ms / 2.0
        } else {
            ms
        }
    }
}

/// KV-2 (`ASTRAL_Q4_SESSIONS`): runs the jobs, up to [`Turns::max`] at once. Every request keeps its state in the block pool and its part of
/// the prefix cache; a turn is one prefill launch or one decode round on the session with that state exchanged in, so each computes
/// exactly what it computes alone. Alone, a request exchanges nothing.
fn serve_turns(b: &mut Backend, rx: &JobReceiver) {
    let mut run: Vec<Active> = Vec::new();
    loop {
        if run.is_empty() {
            if let Some(Err(e)) = b.park.as_mut().map(Park::stop_out) {
                eprintln!("astral: {e}");
            }
            let job = match wait_job(b, rx) {
                Ok(Some(job)) => job,
                Ok(None) => continue,
                Err(_) => return,
            };
            if over_already(b, &job) {
                continue;
            }
            let mut a = new_turn(b, &run, job);
            match begin(b, &mut a) {
                Ok(()) => run.push(a),
                Err(e) => {
                    finish(b, &mut a, Err(e));
                    after_job(b, rx);
                }
            }
        }
        while let Some(id) = run.iter().find(|a| a.job.cancel.load(Ordering::Relaxed)).map(|a| a.id) {
            end_turns(b, rx, &mut run, id, Ok("cancelled"));
        }
        back_from_host(b, rx, &mut run);
        admit(b, rx, &mut run);
        if run.iter().any(runs) {
            let ms = take_turn(b, rx, &mut run);
            move_along(b, rx, &mut run, ms);
            if let Err(e) = write_ahead(b, &run) {
                eprintln!("astral: a copy to the host between the turns failed ({e})");
            }
        } else {
            // Nothing to run meanwhile: the copies all at once.
            move_along(b, rx, &mut run, f64::INFINITY);
        }
        if let Some(t) = b.turns.as_mut() {
            t.last = (!run.is_empty()).then_some(t.last).flatten();
        }
    }
}

/// KV-2: `job` as a running request beside `run`: it starts level with the one of its class that used the least time.
fn new_turn(b: &mut Backend, run: &[Active], job: Job) -> Active {
    let mut a = Active::new(b, job);
    if let Some(t) = b.turns.as_mut() {
        t.ids += 1;
        a.id = t.ids;
    }
    a.vt = level(run, a.job.class);
    a
}

/// KV-2: ends a request whose state is gone or was never the session's.
fn drop_turn(b: &Backend, a: Active, result: Result<&'static str>) {
    trace_end(b, &a.job, result.as_ref().ok().copied().unwrap_or("error"), &a.st, 0);
    if let Err(e) = result {
        eprintln!("astral: a request failed without a state: {e}");
        let _ = a.job.tx.send(Event::Error(e.to_string()));
    }
}

/// KV-2: one launch or one round of the request whose turn it is; its milliseconds.
fn take_turn(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>) -> f64 {
    let (ids, t): (Vec<u64>, Vec<Turn>) = run
        .iter()
        .filter(|a| runs(a))
        .map(|a| {
            let prefill = match &a.ph {
                Phase::Prefill(p) => Some((p.left(a.job.prompt.len()), a.job.queued.elapsed())),
                Phase::Decode(_) => None,
            };
            (a.id, Turn { class: a.job.class, vt: a.vt, prefill })
        })
        .unzip();
    let Some(mut id) = b.turns.as_mut().and_then(|x| x.next(&t)).map(|i| ids[i]) else { return 0.0 };
    match company(b, run, id) {
        Company::Alone => {}
        Company::First(one) => id = one,
        Company::These(ids) => return merged_turn(b, rx, run, &ids),
    }
    if !activate(b, run, id) {
        return 0.0;
    }
    let Some(i) = index(run, id) else { return 0.0 };
    if !run[i].opened {
        let mut a = run.remove(i);
        let r = open_turn(b, run, &mut a);
        run.push(a);
        if let Err(e) = r {
            end_turns(b, rx, run, id, Err(e));
            return 0.0;
        }
    }
    let Some(i) = index(run, id) else { return 0.0 };
    let (class, prefill) = (run[i].job.class, matches!(run[i].ph, Phase::Prefill(_)));
    let at = b.s.committed() as usize;
    if !prefill && b.s.rows_ready() < (at + ROWS_ROUND).min(b.s.capacity as usize) {
        match make_rows(b, run, at + ROWS_AHEAD, class) {
            Ok(true) => {}
            // No room to go on: another one's turn, and this one waits on the host.
            Ok(false) => {
                let next = run.iter().find(|a| matches!(a.place, Place::Aside(_))).map(|a| a.id);
                let gone = next.is_some_and(|n| activate(b, run, n)) && matches!(set_aside(b, run, id), Ok(true));
                if !gone {
                    end_turns(b, rx, run, id, Err(AstralError::Invalid("the KV pool has no room for the request to go on".into())));
                }
                return 0.0;
            }
            Err(e) => {
                end_turns(b, rx, run, id, Err(e));
                return 0.0;
            }
        }
    } else if !prefill
        && b.s.rows_ready() < (at + ROWS_AHEAD / 2).min(b.s.capacity as usize)
        && let Err(e) = grow_early(b, run, id, at + ROWS_AHEAD, class)
    {
        end_turns(b, rx, run, id, Err(e));
        return 0.0;
    }
    if prefill && let Err(e) = make_checkpoint_room(b, run, class) {
        end_turns(b, rx, run, id, Err(e));
        return 0.0;
    }
    let n = run.len();
    let moving = b.park.as_ref().is_some_and(|p| p.out.is_some()) || run.iter().any(|a| matches!(a.place, Place::Coming(_)));
    let t = Instant::now();
    if let Some(l) = b.turns.as_ref().and_then(|x| x.last) {
        let between = t.duration_since(l).as_secs_f64() * 1e3;
        for a in run.iter_mut().filter(|a| a.st.turns > 0) {
            a.st.between_ms = a.st.between_ms.max(between);
        }
    }
    // KV-3: a launch of this one alone writes over the rows the others' states or draft contexts still lack.
    let r = settle_aside(b, run);
    let Some(a) = run.iter_mut().find(|a| a.id == id) else { return 0.0 };
    a.st.now_moving = moving;
    let r = r.and_then(|()| advance(b, a, &|_, _| false));
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let st = &mut a.st;
    (st.turns, st.sessions) = (st.turns + 1, st.sessions.max(n));
    *(if prefill { &mut st.own_ms.0 } else { &mut st.own_ms.1 }) += ms;
    if !prefill {
        let m = &mut st.moving[usize::from(!moving)];
        *m = (m.0 + 1, m.1 + ms);
    }
    if let Some(x) = b.turns.as_mut() {
        a.vt += x.charge(class, prefill, ms);
        x.last = Some(Instant::now());
    }
    match r {
        Ok(None) => {}
        Ok(Some(f)) => end_turns(b, rx, run, id, Ok(f)),
        Err(e) => end_turns(b, rx, run, id, Err(e)),
    }
    ms
}

/// KV-3: who shares the next decode round with the request whose turn it is.
enum Company {
    Alone,
    /// This one runs alone first: its rows have to grow.
    First(u64),
    These(Vec<u64>),
}

/// KV-3 (`ASTRAL_Q4_MERGE`): the requests whose rounds go into one verify with `id`'s: every one that decodes in speculative rounds, but
/// at most [`Turns::side`] background ones beside an interactive one (those that used the least time). While a prefill waits for turns only
/// those of `id`'s class: the interactive ones then keep their share of the time to themselves.
fn company(b: &Backend, run: &[Active], id: u64) -> Company {
    let Some((t, me)) = b.turns.as_ref().filter(|t| t.merge > 0).zip(run.iter().find(|a| a.id == id)) else { return Company::Alone };
    let (block, cap) = (b.block, b.s.capacity as usize);
    let at = |a: &Active| match &a.place {
        Place::Here => Some((b.s.committed() as usize, b.s.rows_ready())),
        Place::Aside(k) => Some((k.slot.pos() as usize, k.slot.rows_ready())),
        _ => None,
    };
    let able = |a: &Active| matches!(&a.ph, Phase::Decode(d) if d.spec && d.lead == 0) && at(a).is_some_and(|(p, _)| p + block <= cap);
    if !able(me) {
        return Company::Alone;
    }
    let waits = run.iter().any(|a| runs(a) && matches!(a.ph, Phase::Prefill(_)));
    let mut with: Vec<&Active> = run.iter().filter(|a| able(a) && (!waits || a.job.class == me.job.class)).collect();
    with.sort_by(|a, b| a.job.class.cmp(&b.job.class).then(a.vt.total_cmp(&b.vt)));
    let main = with.iter().filter(|a| a.job.class == Class::Interactive).count();
    if main > 0 {
        with.truncate(main + t.side);
    }
    with.truncate(t.merge);
    if with.len() < 2 {
        return Company::Alone;
    }
    // Rows are mapped in a round of its own ([`take_turn`]): at once when few are left, now and then while copies can still make room.
    let short = |a: &&&Active| at(a).is_some_and(|(p, r)| r < (p + ROWS_ROUND).min(cap) || (r < (p + ROWS_AHEAD / 2).min(cap) && a.st.rounds.is_multiple_of(64)));
    if let Some(a) = with.iter().find(short) {
        return Company::First(a.id);
    }
    Company::These(with.iter().map(|a| a.id).collect())
}

/// KV-3: the running requests' states beside the session's brought up to date ([`Session::settle_slots`]).
fn settle_aside(b: &mut Backend, run: &mut [Active]) -> Result<()> {
    let mut of: Vec<&mut StateSlot> = run
        .iter_mut()
        .filter_map(|a| match &mut a.place {
            Place::Aside(k) if k.slot.lacks() => Some(&mut k.slot),
            _ => None,
        })
        .collect();
    b.s.settle_slots(&mut of)
}

/// KV-3: one request in a merged round.
struct Part {
    /// Its index among the running ones, and its state (None: the session's own).
    i: usize,
    kept: Option<Box<Kept>>,
    c0: u64,
    /// The anchor, then the drafts to verify (empty: it only gets its state's updates).
    step: Vec<u32>,
    chance: Vec<f32>,
    dist: Vec<Vec<(u32, f64)>>,
    looked: bool,
    acc: usize,
    left: usize,
    propose: Duration,
}

/// KV-3: how many of the drafts of each (their chances to be right so far, the most likely first in each) go into a verify of `rows` rows:
/// every one's anchor, then the likeliest drafts, an interactive one's before a background one's.
fn share_rows(rows: usize, of: &[(bool, &[f32])]) -> Vec<usize> {
    let mut n = vec![0usize; of.len()];
    for _ in of.len()..rows {
        let best = of.iter().enumerate().filter_map(|(i, (main, c))| c.get(n[i]).map(|&p| (*main, p, i))).max_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(b.2.cmp(&a.2)));
        let Some((_, _, i)) = best else { break };
        n[i] += 1;
    }
    n
}

/// KV-3: how many of `rows` further rows of a proposal each gets, by its class (true: interactive) and how often its drafts were right
/// lately (q: its k-th draft counts q^k, an interactive one's double).
fn block_rows(rows: usize, of: &[(bool, f32)]) -> Vec<usize> {
    let mut n = vec![0usize; of.len()];
    for _ in 0..rows {
        let worth = |i: usize| of[i].1.clamp(0.05, 0.98).powi(n[i] as i32 + 1) * if of[i].0 { 2.0 } else { 1.0 };
        let Some(i) = (0..of.len()).max_by(|&a, &b| worth(a).total_cmp(&worth(b)).then(b.cmp(&a))) else { break };
        n[i] += 1;
    }
    n
}

/// KV-3: one decode round of the requests `ids` in one verify; its milliseconds.
fn merged_turn(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>, ids: &[u64]) -> f64 {
    let n = run.len();
    let moving = b.park.as_ref().is_some_and(|p| p.out.is_some()) || run.iter().any(|a| matches!(a.place, Place::Coming(_)));
    let t = Instant::now();
    if let Some(l) = b.turns.as_ref().and_then(|x| x.last) {
        let between = t.duration_since(l).as_secs_f64() * 1e3;
        for a in run.iter_mut().filter(|a| a.st.turns > 0) {
            a.st.between_ms = a.st.between_ms.max(between);
        }
    }
    // Their states are taken out of their places for the round.
    let mut parts: Vec<Part> = Vec::with_capacity(run.len());
    for (i, a) in run.iter_mut().enumerate() {
        let member = ids.contains(&a.id);
        let (lacks, c0) = match &a.place {
            Place::Here => (b.s.lacks(), b.s.committed()),
            Place::Aside(k) => (k.slot.lacks(), u64::from(k.slot.pos())),
            _ => continue,
        };
        if !member && !lacks {
            continue;
        }
        let kept = match std::mem::replace(&mut a.place, Place::Here) {
            Place::Aside(k) => Some(k),
            _ => None,
        };
        a.st.now_moving = moving;
        let step = match &a.ph {
            Phase::Decode(d) if member => vec![d.t],
            _ => Vec::new(),
        };
        parts.push(Part { i, kept, c0, step, chance: Vec::new(), dist: Vec::new(), looked: false, acc: 0, left: 0, propose: Duration::ZERO });
    }
    let r = merged_round(b, run, &mut parts);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let rows: usize = parts.iter().map(|p| p.step.len()).sum();
    for p in parts.iter_mut() {
        let a = &mut run[p.i];
        if let Some(k) = p.kept.take() {
            a.place = Place::Aside(k);
        }
        if p.step.is_empty() {
            continue;
        }
        let part = ms * p.step.len() as f64 / rows.max(1) as f64;
        let st = &mut a.st;
        (st.turns, st.sessions) = (st.turns + 1, st.sessions.max(n));
        st.own_ms.1 += ms;
        let m = &mut st.moving[usize::from(!moving)];
        *m = (m.0 + 1, m.1 + ms);
        if let Some(x) = b.turns.as_mut() {
            a.vt += x.charge(a.job.class, false, part);
        }
    }
    if let Some(x) = b.turns.as_mut() {
        x.last = Some(Instant::now());
    }
    let mut over: Vec<(u64, Result<&'static str>)> = Vec::new();
    match r {
        Ok(()) => {
            for id in parts.iter().filter(|p| !p.step.is_empty()).map(|p| run[p.i].id).collect::<Vec<_>>() {
                match close_after(b, run, id) {
                    Ok(None) => {}
                    Ok(Some(f)) => over.push((id, Ok(f))),
                    Err(e) => over.push((id, Err(e))),
                }
            }
        }
        // Every state in it is undefined: the session's own first, so that the others can take the session over to end.
        Err(e) => {
            let mut of: Vec<(bool, u64)> = parts.iter().map(|p| (!matches!(run[p.i].place, Place::Here), run[p.i].id)).collect();
            of.sort_unstable();
            over.extend(of.into_iter().map(|(_, id)| (id, Err(AstralError::Invalid(format!("a round of several requests failed: {e}"))))));
        }
    }
    for (id, f) in over {
        end_turns(b, rx, run, id, f);
    }
    ms
}

/// KV-3: after a merged round: the closing text of a request whose thinking budget it spent ([`force_close`]); the finish of one that is over.
fn close_after(b: &mut Backend, run: &mut Vec<Active>, id: u64) -> Result<Option<&'static str>> {
    let fin = |a: &Active| match &a.ph {
        Phase::Decode(d) => (d.fin, d.t),
        Phase::Prefill(_) => (None, 0),
    };
    let Some((f, last)) = index(run, id).map(|i| fin(&run[i])) else { return Ok(None) };
    if f == Some("budget") {
        if !activate(b, run, id) {
            return Ok(None);
        }
        settle_aside(b, run)?;
        let Some(a) = run.iter_mut().find(|a| a.id == id) else { return Ok(None) };
        if let Phase::Decode(d) = &mut a.ph {
            (d.t, d.fin) = force_close(&mut b.s, &a.job, &mut a.st, last, d.sp.as_ref(), b.gpu_sample, &mut b.sample_scratch)?;
        }
    }
    let Some(a) = run.iter_mut().find(|a| a.id == id) else { return Ok(None) };
    let Phase::Decode(d) = &a.ph else { return Ok(None) };
    if d.fin.is_some() {
        a.st.decode_ms = d.td.elapsed().as_secs_f64() * 1e3;
    }
    Ok(d.fin)
}

/// KV-3: proposes, verifies all rows at once, then judges, sends and commits each request's.
fn merged_round(b: &mut Backend, run: &mut [Active], parts: &mut [Part]) -> Result<()> {
    let most = b.turns.as_ref().map_or(0, |t| t.merge);
    let (gpu, temp) = (b.gpu_sample, b.draft_temp);
    let s = &mut b.s;
    let members = parts.iter().filter(|p| !p.step.is_empty()).count();
    // The interactive ones propose first; the others only while rows are left.
    let mut order: Vec<usize> = (0..parts.len()).filter(|&j| !parts[j].step.is_empty()).collect();
    order.sort_by(|&x, &y| run[parts[x].i].job.class.cmp(&run[parts[y].i].job.class).then(run[parts[x].i].vt.total_cmp(&run[parts[y].i].vt)));
    let mut spare = most.saturating_sub(members);
    let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); parts.len()];
    let one = s.proposes_shares();
    if one {
        // One proposal for all: its rows are shared out before it by how often each one's drafts were right lately. The prompt lookup's
        // hits come first.
        let t = Instant::now();
        let mut rows = vec![0usize; parts.len()];
        for &j in &order {
            let a = &mut run[parts[j].i];
            let Phase::Decode(d) = &mut a.ph else { continue };
            match d.lk.as_mut().and_then(|l| l.propose(&a.st.tokens)) {
                Some(h) => {
                    parts[j].looked = true;
                    parts[j].chance = (1..=h.len()).map(|k| 0.9f32.powi(k as i32)).collect();
                    drafts[j] = h;
                }
                None => rows[j] = 1,
            }
        }
        let hits: usize = order.iter().map(|&j| drafts[j].len().min(if run[parts[j].i].job.class == Class::Interactive { most } else { 1 })).sum();
        let left = spare.saturating_sub(hits);
        let who: Vec<usize> = order.iter().copied().filter(|&j| rows[j] == 1).collect();
        let of: Vec<(bool, f32)> = who.iter().map(|&j| (run[parts[j].i].job.class == Class::Interactive, run[parts[j].i].st.right.unwrap_or(0.75))).collect();
        for (&j, n) in who.iter().zip(block_rows(left, &of)) {
            rows[j] += n;
        }
        let draws: Vec<Draw> = parts
            .iter()
            .map(|p| match (temp, &run[p.i].ph) {
                (Some(r), Phase::Decode(Decode { sp: Some(sp), .. })) => sp.draw(r, p.c0),
                _ => Draw::default(),
            })
            .collect();
        let mut shares: Vec<Share<'_>> = parts.iter_mut().map(|p| Share { slot: p.kept.as_mut().map(|k| &mut k.slot), tokens: &p.step }).collect();
        let got = s.propose_shares(&mut shares, &rows, &draws)?;
        drop(shares);
        for (j, g) in got.into_iter().enumerate().filter(|(j, _)| rows[*j] > 1) {
            (drafts[j], parts[j].chance, parts[j].dist) = (g.ids, g.chance, g.dist);
        }
        for &j in &order {
            parts[j].propose = t.elapsed();
        }
    }
    for &j in order.iter().filter(|_| !one) {
        if spare == 0 {
            break;
        }
        let p = &mut parts[j];
        let a = &mut run[p.i];
        let Phase::Decode(d) = &mut a.ph else { continue };
        let t = Instant::now();
        let hit = d.lk.as_mut().and_then(|l| l.propose(&a.st.tokens));
        p.looked = hit.is_some();
        (drafts[j], p.chance) = match hit {
            // A lookup hit is right more often than the draft's guesses.
            Some(h) => {
                let c = (1..=h.len()).map(|k| 0.9f32.powi(k as i32)).collect();
                (h, c)
            }
            None => s.propose_for(p.kept.as_mut().map(|k| &mut k.slot), d.t)?,
        };
        p.propose = t.elapsed();
        if run[p.i].job.class == Class::Interactive {
            spare = spare.saturating_sub(drafts[j].len());
        }
    }
    let of: Vec<(bool, &[f32])> = order.iter().map(|&j| (run[parts[j].i].job.class == Class::Interactive, parts[j].chance.as_slice())).collect();
    let take = share_rows(most, &of);
    for (&j, k) in order.iter().zip(take) {
        parts[j].left = drafts[j].len() - k;
        parts[j].step.extend_from_slice(&drafts[j][..k]);
    }
    // Candidates for the widest span and top_k among them; each row's are then cut to its own request's.
    let sps = |a: &Active| match &a.ph {
        Phase::Decode(d) => d.sp.as_ref().map(|sp| (sp.span(), sp.top_k as usize)),
        Phase::Prefill(_) => None,
    };
    let asked: Vec<(f32, usize)> = order.iter().filter_map(|&j| sps(&run[parts[j].i])).collect();
    let span = asked.iter().map(|a| a.0).fold(0.0, f32::max);
    let top_k = if asked.iter().any(|a| a.1 == 0) { 0 } else { asked.iter().map(|a| a.1).max().unwrap_or(0) };
    if gpu && !asked.is_empty() {
        s.expect_cands(span, top_k);
    }
    let tv = Instant::now();
    let mut shares: Vec<Share<'_>> = parts.iter_mut().map(|p| Share { slot: p.kept.as_mut().map(|k| &mut k.slot), tokens: &p.step }).collect();
    let rows = s.verify_shares(&mut shares)?;
    drop(shares);
    let found = if gpu && !asked.is_empty() { Some(s.cand_rows(rows, span, top_k)?) } else { None };
    let choice = if order.iter().any(|&j| sps(&run[parts[j].i]).is_none()) { s.choices(rows)? } else { Vec::new() };
    let mut r0 = 0;
    for (j, p) in parts.iter_mut().enumerate() {
        let (at, t) = (r0, p.step.len());
        r0 += t;
        if t == 0 {
            continue;
        }
        let Active { job, st, ph: Phase::Decode(d), .. } = &mut run[p.i] else { continue };
        let ds = &p.step[1..];
        let (acc, next) = match &d.sp {
            None => {
                let c = &choice[at..at + t];
                let acc = ds.iter().zip(c).take_while(|(d, c)| d == c).count();
                (acc, c[acc])
            }
            Some(sp) => judge_found(s, st, sp, found.as_deref().map(|f| &f[at..at + t]), at, &Round { step: &p.step, dist: &p.dist, c0: p.c0 }, &mut b.sample_scratch)?,
        };
        d.t = next;
        let kept = emit_round(job, st, &ds[..acc], next, &mut d.fin);
        let mut share = Share { slot: p.kept.as_mut().map(|k| &mut k.slot), tokens: &p.step };
        s.commit_share(j, &mut share, kept)?;
        if d.fin == Some("budget") {
            // The closing text follows this token ([`close_after`]).
            d.t = if kept < acc { ds[kept] } else { next };
        }
        p.acc = acc;
        if !ds.is_empty() {
            let q = acc as f32 / (acc + usize::from(acc < ds.len())) as f32;
            st.right = Some(st.right.map_or(q, |r| 0.9 * r + 0.1 * q));
        }
        st.rounds += 1;
        st.accepted += acc;
        let m = &mut st.merged;
        *m = (m.0 + 1, m.1 + members, m.2 + rows, m.3 + p.left);
        log_round(st, p.c0, ds.to_vec(), acc, kept, p.looked, tv.checked_sub(p.propose), Some(tv));
    }
    Ok(())
}

/// Q4-21: sends a speculative round's accepted drafts and then `next` until the request ends; returns how many drafts the
/// session keeps (commits). A draft that is a stop token ends the request unsent: it and the drafts after it are not kept, so the
/// state holds the prompt and exactly the tokens sent, and the next request of the conversation continues from it (HX17: a stop
/// among the accepted drafts left the state past the history, and the next request rewound and prefilled the answer again).
/// v3.0.465: a draft that spends the thinking budget is sent but not kept either: [`force_close`] computes the closing text after it.
fn emit_round(job: &Job, st: &mut Stats, accepted: &[u32], next: u32, fin: &mut Option<&'static str>) -> usize {
    for (j, &x) in accepted.iter().chain(std::iter::once(&next)).enumerate() {
        *fin = emit(job, st, x);
        if let Some(f) = *fin {
            return if j >= accepted.len() {
                accepted.len()
            } else if f == "stop" || f == "budget" {
                j
            } else {
                j + 1
            };
        }
    }
    accepted.len()
}

/// Sends one token; Some(finish) when the request is over (a stop token, a stop string found by the client side ([`Job::halt`]:
/// ended as at a stop token), a cancel or the length). v3.0.465: Some("budget") when
/// it is the model's last token the thinking budget allows (sent; the request goes on through [`force_close`]).
fn emit(job: &Job, st: &mut Stats, t: u32) -> Option<&'static str> {
    if job.stop_ids.contains(&t) || job.halt.load(Ordering::Relaxed) {
        return Some("stop");
    }
    if job.cancel.load(Ordering::Relaxed) || job.tx.send(Event::Token(t)).is_err() {
        return Some("cancelled");
    }
    if st.emitted == 0 {
        st.first_ms = st.t_start.map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1e3);
    }
    st.emitted += 1;
    st.tokens.push(t);
    let spent = match (st.think_left, &job.think) {
        (Some(_), Some(b)) if t == b.close => {
            st.think_left = None;
            false
        }
        (Some(n), Some(_)) => {
            st.think_tokens += 1;
            st.think_left = Some(n.saturating_sub(1));
            n <= 1
        }
        _ => false,
    };
    if st.emitted >= job.max_tokens {
        Some("length")
    } else if spent {
        Some("budget")
    } else {
        None
    }
}

/// v3.0.465: the thinking budget is spent at `t` (sent, not in the state yet): sends the closing text ([`crate::engine::ThinkBudget::end`]) and
/// computes it after `t` in one prefill, then sends the answer's first token (greedy, or drawn with `sp`). Returns that token, and
/// the request's finish when it ended.
fn force_close(s: &mut Session, job: &Job, st: &mut Stats, t: u32, sp: Option<&Sampling>, gpu: bool, scratch: &mut SampleScratch) -> Result<(u32, Option<&'static str>)> {
    let Some(b) = job.think.as_ref() else { return Ok((t, None)) };
    st.think_left = None;
    st.think_forced = true;
    if s.committed() + 1 + b.end.len() as u64 > u64::from(s.capacity) {
        return Ok((t, Some("length")));
    }
    for &x in &b.end {
        if let Some(f) = emit(job, st, x) {
            return Ok((x, Some(f)));
        }
    }
    let mut seq = Vec::with_capacity(b.end.len() + 1);
    seq.push(t);
    seq.extend_from_slice(&b.end);
    let stop = |_: usize| job.cancel.load(Ordering::Relaxed);
    let next = match sp {
        None => match s.prefill_greedy_until_marked(&seq, &[], stop, |_: &mut Session, _: usize| Ok(()))? {
            Some(x) => x,
            None => return Ok((t, Some("cancelled"))),
        },
        Some(sp) => {
            if !s.prefill_launch_until(&seq, stop)? {
                return Ok((t, Some("cancelled")));
            }
            draw_row0(s, st, sp, gpu, scratch)?
        }
    };
    let fin = emit(job, st, next);
    Ok((next, fin))
}

/// What a prefill launch came to.
enum Launched {
    More,
    Done,
    /// Not made: a cancel, or the job gave way.
    Stopped,
}

/// A request's prefill, one launch at a time.
struct Prefill {
    /// Q4-26 (`ASTRAL_Q4_PREFIX_POOL`): a prompt is prefilled to each end of its leading system turns that the state does not hold
    /// yet, one after another, and the state at each is stored as a shared prefix (when the pool has none of it), so that a new
    /// conversation of the same client starts from the longest it shares. A request that starts from the pool prefills the rest in
    /// the same launches as one that stored it.
    anchors: Vec<usize>,
    next: usize,
    /// Where the part being prefilled starts, its launches, and whether it is the last part (the rest of the prompt).
    start: usize,
    run: Option<PrefillRun>,
    rest: bool,
    endp: Option<usize>,
    t0: Instant,
}

impl Prefill {
    /// Of `job`'s prompt after its first `start` tokens, which the state holds.
    fn new(park: Option<&Park>, job: &Job, start: usize) -> Self {
        let anchors = match park.filter(|p| p.pool_max > 0) {
            Some(p) if p.pool_first => spaced(job.anchors.iter().copied().filter(|&a| a < job.prompt.len()), p.pool_min),
            Some(p) => job.anchors.iter().copied().filter(|&a| a >= p.pool_min && a < job.prompt.len()).collect(),
            None => Vec::new(),
        };
        Prefill { anchors, next: 0, start, run: None, rest: false, endp: None, t0: Instant::now() }
    }

    /// The exact prompt tokens left to prefill.
    fn left(&self, prompt: usize) -> usize {
        prompt.saturating_sub(self.start + self.run.as_ref().map_or(0, PrefillRun::done))
    }

    fn next_segment(&mut self, pc: &Option<PrefixCache>, job: &Job) -> (std::ops::Range<usize>, Vec<usize>) {
        while self.anchors.get(self.next).is_some_and(|&a| a <= self.start) {
            self.next += 1;
        }
        if let Some(&a) = self.anchors.get(self.next) {
            return (self.start..a, Vec::new());
        }
        self.rest = true;
        // Q4-21 (ASTRAL_Q4_REUSE_CK): a host checkpoint at each mark point, taken between the prefill's launches.
        // Q4-21 (ASTRAL_Q4_REUSE_END): and at the prefill's end point when it is not a grid point.
        let (start, len) = (self.start, job.prompt.len());
        let grid: Vec<usize> = pc.as_ref().map(|pc| pc.mark_points(start, len)).unwrap_or_default();
        self.endp = pc.as_ref().and_then(|pc| pc.end_point(start, len)).filter(|p| !grid.contains(p));
        let mut marks: Vec<usize> = grid.iter().copied().chain(self.endp).map(|m| m - start).collect();
        marks.sort_unstable();
        (start..len, marks)
    }

    fn plan(&mut self, s: &Session, pc: &Option<PrefixCache>, job: &Job) -> Result<PrefillRun> {
        let (range, marks) = self.next_segment(pc, job);
        s.prefill_start(&job.prompt[range], &marks)
    }

    fn launch(&mut self, s: &mut Session, pc: &mut Option<PrefixCache>, park: &mut Option<Park>, job: &Job, st: &mut Stats, gate: &dyn Fn(&Job, usize) -> bool) -> Result<Launched> {
        // Before each prefill launch: a cancel, or (Q4-25) the job giving way, with the exact prompt tokens left.
        let left = self.left(job.prompt.len());
        if job.cancel.load(Ordering::Relaxed) || gate(job, left) {
            s.drop_staged();
            return Ok(Launched::Stopped);
        }
        let mut run = match self.run.take() {
            Some(r) => r,
            None => self.plan(s, pc, job)?,
        };
        let mark = s.prefill_next(&mut run)?;
        if let (Some(o), Some(pc)) = (mark.filter(|_| self.rest), pc.as_mut()) {
            let at = self.start + o;
            let r = pc.mark(s, &job.prompt[..at], self.endp == Some(at));
            if r.is_err() {
                s.drop_staged();
            }
            r?;
        }
        if !run.is_done() {
            self.run = Some(run);
            return Ok(Launched::More);
        }
        if self.rest {
            return Ok(Launched::Done);
        }
        if let (Some(&a), Some(p)) = (self.anchors.get(self.next), park.as_mut()) {
            // The state at an anchor fewer than `pool_min` tokens before the next is not stored (that one holds almost all of it); the
            // prefill is split there all the same, so that every path to the rest runs the same launches.
            let keep = self.anchors.get(self.next + 1).is_none_or(|&n| n - a >= p.pool_min);
            let t = Instant::now();
            let stored = keep && p.store(s, &job.prompt[..a])?;
            st.pool = if stored || st.pool == "stored" { "stored" } else { "split" };
            st.pool_ms += t.elapsed().as_secs_f64() * 1e3;
            self.start = a;
        }
        Ok(Launched::More)
    }
}

/// A request's decode, one round at a time: a plain step, or a speculative round (anchor and drafts verified in one launch).
struct Decode {
    /// The last token sent, not in the state yet; the finish once the request is over.
    t: u32,
    fin: Option<&'static str>,
    /// None: greedy.
    sp: Option<Sampling>,
    spec: bool,
    /// Plain steps still to make before the speculative rounds (Q4-21 `ASTRAL_Q4_SPEC_SAMPLE_LEAD`).
    lead: usize,
    lk: Option<Lookup>,
    td: Instant,
}

impl Decode {
    /// After the prefill's last launch (begun at `t0`): the first token.
    fn start(s: &mut Session, pc: &mut Option<PrefixCache>, scratch: &mut SampleScratch, job: &Job, st: &mut Stats, k: Knobs, t0: Instant) -> Result<Self> {
        let sp = job.sampling.map(|(temp, top_p, seed)| Sampling { temp, top_p, top_k: job.top_k, seed });
        let mut t = match &sp {
            None => s.greedy_last()?,
            Some(sp) => draw_row0(s, st, sp, k.gpu_sample, scratch)?,
        };
        if let Some(pc) = pc.as_mut() {
            pc.prefilled(s, &job.prompt)?;
        }
        st.prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        let td = Instant::now();
        let mut fin = emit(job, st, t);
        if fin == Some("budget") {
            (t, fin) = force_close(s, job, st, t, sp.as_ref(), k.gpu_sample, scratch)?;
        }
        let spec = job.use_draft && s.draft().is_some() && (sp.is_none() || k.spec_sample);
        st.mode = match (sp.is_some(), spec) {
            (true, true) => "spec-sampled",
            (true, false) => "plain-sampled",
            (false, true) => "spec",
            (false, false) => "plain",
        };
        let limit = (job.prompt.len() + job.max_tokens).min(s.capacity as usize);
        let lk = k.lookup.filter(|_| spec).map(|(n, min)| Lookup::new(n, min, (k.block - 1) as usize, &job.prompt, limit));
        let lead = if spec && sp.is_some() { k.spec_lead } else { 0 };
        Ok(Decode { t, fin, sp, spec, lead, lk, td })
    }

    fn round(&mut self, s: &mut Session, park: &mut Option<Park>, scratch: &mut SampleScratch, job: &Job, st: &mut Stats, k: Knobs) -> Result<()> {
        round_room(park, s)?;
        let spec = self.spec && self.lead == 0;
        if s.committed() + if spec { k.block } else { 1 } > u64::from(s.capacity) {
            self.fin = Some("length");
            return Ok(());
        }
        if spec {
            return self.spec_round(s, scratch, job, st, k);
        }
        self.lead = self.lead.saturating_sub(1);
        self.t = match &self.sp {
            Some(sp) => sampled_step(s, st, sp, k.gpu_sample, self.t, scratch)?,
            None => s.step_greedy(self.t)?,
        };
        self.fin = emit(job, st, self.t);
        if self.fin == Some("budget") {
            (self.t, self.fin) = force_close(s, job, st, self.t, self.sp.as_ref(), k.gpu_sample, scratch)?;
        }
        Ok(())
    }

    fn spec_round(&mut self, s: &mut Session, scratch: &mut SampleScratch, job: &Job, st: &mut Stats, k: Knobs) -> Result<()> {
        let c0 = s.committed();
        let tp = st.round_log.is_some().then(Instant::now);
        let hit = self.lk.as_mut().and_then(|l| l.propose(&st.tokens));
        let looked = hit.is_some();
        let Guess { ids: drafts, dist, .. } = match (hit, k.draft_temp.zip(self.sp.as_ref())) {
            (Some(ids), _) => Guess { ids, ..Guess::default() },
            (None, Some((r, sp))) => s.propose_drawn(self.t, sp.draw(r, c0))?,
            (None, None) => Guess { ids: s.propose(self.t, None)?, ..Guess::default() },
        };
        let tv = tp.map(|_| Instant::now());
        let mut step = Vec::with_capacity(drafts.len() + 1);
        step.push(self.t);
        step.extend_from_slice(&drafts);
        let (acc, next) = match &self.sp {
            None => {
                let choice = s.verify_greedy(&step)?;
                let acc = drafts.iter().zip(&choice).take_while(|(d, c)| d == c).count();
                (acc, choice[acc])
            }
            Some(sp) => judge_rows(s, st, sp, k.gpu_sample, &Round { step: &step, dist: &dist, c0 }, scratch)?,
        };
        self.t = next;
        let kept = emit_round(job, st, &drafts[..acc], next, &mut self.fin);
        s.commit(kept)?;
        let spent = (self.fin == Some("budget")).then(|| if kept < acc { drafts[kept] } else { next });
        st.rounds += 1;
        st.accepted += acc;
        log_round(st, c0, drafts, acc, kept, looked, tp, tv);
        if let Some(last) = spent {
            (self.t, self.fin) = force_close(s, job, st, last, self.sp.as_ref(), k.gpu_sample, scratch)?;
        }
        Ok(())
    }
}

/// A round to judge: the anchor and the drafts, from position `c0`, and the distribution each draft was drawn from (none: not drawn).
struct Round<'a> {
    step: &'a [u32],
    dist: &'a [Vec<(u32, f64)>],
    c0: u64,
}

/// Q4-21: a sampled speculative round's verify of `step` (the anchor, then the drafts) from position `c0`: how many drafts are accepted
/// and the token after them.
fn judge_rows(s: &mut Session, st: &mut Stats, sp: &Sampling, gpu: bool, r: &Round<'_>, scratch: &mut SampleScratch) -> Result<(usize, u32)> {
    if gpu {
        s.expect_cands(sp.span(), sp.top_k as usize);
    }
    let rows = s.verify_rows(r.step)?;
    let found = if gpu { Some(s.cand_rows(rows, sp.span(), sp.top_k as usize)?) } else { None };
    judge_found(s, st, sp, found.as_deref(), 0, r, scratch)
}

/// [`judge_rows`] on the last verify's rows from `at` on, whose candidates are `found` (within the request's span or a wider one).
fn judge_found(s: &Session, st: &mut Stats, sp: &Sampling, found: Option<&[Cands]>, at: usize, r: &Round<'_>, scratch: &mut SampleScratch) -> Result<(usize, u32)> {
    let Round { step, dist, c0 } = *r;
    let (span, top_k, drafts) = (sp.span(), sp.top_k as usize, &step[1..]);
    let mut acc = 0;
    for i in 0..step.len() {
        let m = match found {
            Some(f) => match &f[i] {
                (m, Some(c)) => {
                    let lo = *m - span;
                    scratch.cands.clear();
                    scratch.cands.extend(c.iter().copied().filter(|p| p.1 >= lo));
                    *m
                }
                (_, None) => {
                    st.sample_full_rows += 1;
                    let logits = s.logits_row(at + i)?;
                    host_cands_into(&logits, span, top_k, &mut scratch.cands)
                }
            },
            None => {
                let logits = s.logits_row(at + i)?;
                host_cands_into(&logits, span, top_k, &mut scratch.cands)
            }
        };
        let mass = sp.dist_into(m, &mut scratch.cands, &mut scratch.weights);
        let pos = c0 + i as u64 + 1;
        match drafts.get(i) {
            Some(&d) => match dist.get(i).map_or_else(|| judge(&scratch.weights, mass, d, sp.seed, pos), |q| judge_drawn(&scratch.weights, mass, d, q, sp.seed, pos)) {
                None => acc += 1,
                Some(x) => return Ok((acc, x)),
            },
            None => return Ok((acc, pick(&scratch.weights, unit(sp.seed, pos) * mass))),
        }
    }
    Ok((acc, 0))
}

/// A uniform draw in [0, 1) from the seed and the position (SplitMix64).
fn unit(seed: u64, pos: u64) -> f64 {
    let mut z = (seed ^ pos.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// Draws one token at `s.committed()` from row 0 of the last launch's logits (candidates on the GPU when `gpu` is active).
fn draw_row0(s: &mut Session, st: &mut Stats, sp: &Sampling, gpu: bool, scratch: &mut SampleScratch) -> Result<u32> {
    let span = sp.span();
    let top_k = sp.top_k as usize;
    let mass = if gpu {
        match s.cand_rows(1, span, top_k)?.pop() {
            Some((m, Some(mut c))) => sp.dist_into(m, &mut c, &mut scratch.weights),
            _ => {
                st.sample_full_rows += 1;
                let logits = s.logits_row(0)?;
                let m = host_cands_into(&logits, span, top_k, &mut scratch.cands);
                sp.dist_into(m, &mut scratch.cands, &mut scratch.weights)
            }
        }
    } else {
        let logits = s.logits_row(0)?;
        let m = host_cands_into(&logits, span, top_k, &mut scratch.cands);
        sp.dist_into(m, &mut scratch.cands, &mut scratch.weights)
    };
    Ok(pick(&scratch.weights, unit(sp.seed, s.committed()) * mass))
}

/// Q4-21: one plain step of a sampled request: consumes `t` and draws the next token (candidates on the GPU with `gpu`).
fn sampled_step(s: &mut Session, st: &mut Stats, sp: &Sampling, gpu: bool, t: u32, scratch: &mut SampleScratch) -> Result<u32> {
    s.step_launch(t)?;
    draw_row0(s, st, sp, gpu, scratch)
}

/// Q4-21: a draw never takes a token whose weight exp((logit - max) / temperature) is below exp(-SAMPLE_NATS), about 2e-9
/// of the most likely token's: the candidates are then a few hundred, found on the GPU (ASTRAL_Q4_GPU_SAMPLE) or the host alike.
const SAMPLE_NATS: f32 = 20.0;

/// Q4-21 (ASTRAL_Q4_SPEC_SAMPLE): the acceptance draw of a position uses another stream than its token draw.
const ACCEPT_SALT: u64 = 0x5DEE_CE66_D1A4_F00D;
/// The draws of the drafts, apart from both others at the same position.
const DRAFT_SALT: u64 = 0x2B99_2DDF_A232_49D6;

/// A request's sampling: temperature, top_p, top_k (0: off; audit F4) and seed.
struct Sampling {
    temp: f32,
    top_p: f32,
    top_k: u32,
    seed: u64,
}

impl Sampling {
    /// The candidates' logit span: weight >= exp(-SAMPLE_NATS) at this temperature.
    fn span(&self) -> f32 {
        SAMPLE_NATS * self.temp
    }

    /// How the drafts after position `c0` are drawn at `r` times the request's temperature.
    fn draw(&self, r: f32, c0: u64) -> Draw {
        let mut d = Draw { it: 1.0 / (r * self.temp), ..Draw::default() };
        for (u, pos) in d.u.iter_mut().zip(c0 + 1..) {
            *u = unit(self.seed ^ DRAFT_SALT, pos) as f32;
        }
        d
    }

    /// The distribution a row's candidates `(max, [(id, logit)])` give: by logit (ties by id), the first top_k, then the smallest
    /// prefix whose weight reaches top_p of theirs; writes `(id, weight)` into `w` and returns the weights' sum.
    fn dist_into(&self, max: f32, c: &mut Vec<(u32, f32)>, w: &mut Vec<(u32, f64)>) -> f64 {
        let by = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let k = self.top_k as usize;
        if k > 0 && k < c.len() {
            // The order is total, so the first k are the same as a full sort's.
            c.select_nth_unstable_by(k, by);
            c.truncate(k);
        }
        c.sort_unstable_by(by);
        let inv = 1.0 / f64::from(self.temp);
        w.clear();
        w.extend(c.iter().map(|&(i, x)| (i, ((f64::from(x) - f64::from(max)) * inv).exp())));
        let total: f64 = w.iter().map(|p| p.1).sum();
        if self.top_p < 1.0 {
            let goal = f64::from(self.top_p) * total;
            let mut acc = 0.0;
            if let Some(k) = w.iter().position(|p| {
                acc += p.1;
                acc >= goal
            }) {
                w.truncate(k + 1);
            }
        }
        w.iter().map(|p| p.1).sum()
    }

    /// Convenience wrapper over [`Sampling::dist_into`] returning an owned weights vector.
    #[cfg(test)]
    fn dist(&self, (max, mut c): (f32, Vec<(u32, f32)>)) -> (Vec<(u32, f64)>, f64) {
        let mut w = Vec::with_capacity(c.len());
        let mass = self.dist_into(max, &mut c, &mut w);
        (w, mass)
    }
}

/// A row's candidates from the device: its largest finite logit, and the (index, logit) pairs (None: too many).
type Cands = (f32, Option<Vec<(u32, f32)>>);

/// Whether candidate `a` ranks ahead of `b` in the sampling order (`logit desc, id asc`).
#[inline]
fn cand_better(a: (u32, f32), b: (u32, f32)) -> bool {
    a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)).is_gt()
}

/// Restores the min-heap invariant (worst candidate at `heap[0]`) from `pos` downward.
#[inline]
fn sift_down(heap: &mut [(u32, f32)], mut pos: usize) {
    let n = heap.len();
    loop {
        let left = 2 * pos + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let worst = if right < n && cand_better(heap[left], heap[right]) { right } else { left };
        if !cand_better(heap[pos], heap[worst]) {
            break;
        }
        heap.swap(pos, worst);
        pos = worst;
    }
}

/// A row's candidates read on the host into `out`: its largest finite logit and every finite `(index, logit)` within `span` of it
/// (the bound computed in f32 as in `astral_q4_sample_cand`). When `0 < top_k <= SAMPLE_CAP`, maintains a bounded top-`k` set in a
/// single pass so the host fallback avoids scanning twice or growing `out` past `top_k`.
fn host_cands_into(l: &[f32], span: f32, top_k: usize, out: &mut Vec<(u32, f32)>) -> f32 {
    out.clear();
    if top_k > 0 && top_k <= SAMPLE_CAP {
        if out.capacity() < top_k {
            out.reserve(top_k);
        }
        let mut iter = l.iter().enumerate();
        for (i, &x) in iter.by_ref() {
            if x.is_finite() {
                out.push((i as u32, x));
                if out.len() == top_k {
                    break;
                }
            }
        }
        if out.is_empty() {
            return f32::NEG_INFINITY;
        }
        if out.len() == top_k {
            for p in (0..top_k / 2).rev() {
                sift_down(out, p);
            }
            let mut min_val = out[0].1;
            for (i, &x) in iter {
                if x >= min_val && x.is_finite() {
                    let cand = (i as u32, x);
                    if cand_better(cand, out[0]) {
                        out[0] = cand;
                        sift_down(out, 0);
                        min_val = out[0].1;
                    }
                }
            }
        }
        let m = out.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
        let lo = m - span;
        out.retain(|p| p.1 >= lo);
        return m;
    }
    let m = l.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        return m;
    }
    let lo = m - span;
    out.extend(l.iter().enumerate().filter(|(_, x)| x.is_finite() && **x >= lo).map(|(i, &x)| (i as u32, x)));
    m
}

/// A row's candidates read on the host: its largest finite logit and every finite (index, logit) within `span` of it, the same
/// set as `astral_q4_sample_cand` (the bound computed in f32 as there).
#[cfg(test)]
fn host_cands(l: &[f32], span: f32) -> (f32, Vec<(u32, f32)>) {
    let mut c = Vec::new();
    let m = host_cands_into(l, span, 0, &mut c);
    (m, c)
}

/// The first token at which the running weight passes `target` (the last one if none does; 0 for none).
fn pick(w: &[(u32, f64)], target: f64) -> u32 {
    let mut c = 0.0;
    for &(i, p) in w {
        c += p;
        if target < c {
            return i;
        }
    }
    w.last().map_or(0, |p| p.0)
}

/// Q4-21 (ASTRAL_Q4_SPEC_SAMPLE): the draft's token `d` at `pos` (the draft is greedy: it proposes `d` with probability 1) is
/// accepted with the target's probability of `d` (None); otherwise the token drawn from the target's other tokens. The token at
/// `pos` then follows the target's distribution `w` (speculative sampling with a one-point draft distribution).
fn judge(w: &[(u32, f64)], mass: f64, d: u32, seed: u64, pos: u64) -> Option<u32> {
    let pd = w.iter().find(|p| p.0 == d).map_or(0.0, |p| p.1);
    if unit(seed ^ ACCEPT_SALT, pos) * mass < pd {
        return None;
    }
    let mut rm = 0.0;
    let mut last = None;
    for &(i, p) in w {
        if i != d {
            rm += p;
            last = Some(i);
        }
    }
    let Some(last) = last else {
        return Some(d);
    };
    let target = unit(seed, pos) * rm;
    let mut c = 0.0;
    for &(i, p) in w {
        if i != d {
            c += p;
            if target < c {
                return Some(i);
            }
        }
    }
    Some(last)
}

/// [`judge`] for a draft drawn from `q` (probabilities): accepted with probability min(1, p / q) for the target's p, else replaced by a
/// draw from what p has over q. The token at `pos` follows the target's distribution whatever q is.
fn judge_drawn(w: &[(u32, f64)], mass: f64, d: u32, q: &[(u32, f64)], seed: u64, pos: u64) -> Option<u32> {
    let of = |v: &[(u32, f64)], t: u32| v.iter().find(|p| p.0 == t).map_or(0.0, |p| p.1);
    if unit(seed ^ ACCEPT_SALT, pos) * of(q, d) < of(w, d) / mass {
        return None;
    }
    let rest: Vec<(u32, f64)> = w.iter().map(|&(i, p)| (i, p / mass - of(q, i))).filter(|p| p.1 > 0.0).collect();
    let rm: f64 = rest.iter().map(|p| p.1).sum();
    Some(if rest.is_empty() { pick(w, unit(seed, pos) * mass) } else { pick(&rest, unit(seed, pos) * rm) })
}

#[cfg(test)]
mod tests {
    use super::residency::{first_out, first_to_go, longest_prefix, oldest, place_of, CopyState, PARK_STALE};
    use super::{
        block_rows, emit_round, host_cands, host_cands_into, judge, judge_drawn, log_round, pick, round_log_json, share_rows, spaced, unit, Class, Lookup, Prefill, PrefillRun, PrefixCache,
        SampleScratch, Sampling, Stats, Turn, Turns, ACCEPT_SALT, SAMPLE_CAP,
    };
    use crate::engine::{self, Event, Job};
    use std::cell::Cell;
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    #[test]
    fn a_prompt_starts_from_the_longest_shared_prefix_it_extends() {
        // Q4-26: only prefixes shorter than the prompt that it starts with; the longest of them.
        let p: [&[u32]; 4] = [&[1, 2], &[1, 2, 3], &[1, 9], &[1, 2, 3, 4]];
        assert_eq!(longest_prefix(p.iter().copied(), &[1, 2, 3, 5]), Some((3, 1)));
        assert_eq!(longest_prefix(p.iter().copied(), &[1, 2, 3, 4]), Some((3, 1)));
        assert_eq!(longest_prefix(p.iter().copied(), &[1, 2, 3, 4, 0]), Some((4, 3)));
        assert_eq!(longest_prefix(p.iter().copied(), &[7, 1, 2]), None);
        assert_eq!(longest_prefix([&[][..]].into_iter(), &[1]), None);
        let t = std::time::Instant::now();
        let later = t + std::time::Duration::from_secs(1);
        assert_eq!(oldest([later, t, later].into_iter()), Some(1));
        assert_eq!(oldest(std::iter::empty()), None);
    }

    #[test]
    fn a_prefix_is_stored_at_the_first_of_two_ends_close_together() {
        let at = |ends: &[usize], min| spaced(ends.iter().copied(), min);
        // pi: the tools, then a system message with the working directory; Codex: both ends far apart.
        assert_eq!(at(&[1516, 1659], 1024), [1516]);
        assert_eq!(at(&[4047, 8028], 1024), [4047, 8028]);
        // Few tools: the first end alone is too short, the second is not.
        assert_eq!(at(&[612, 1106], 1024), [1106]);
        assert_eq!(at(&[1024, 2048], 1024), [1024, 2048]);
        assert_eq!(at(&[1023, 2046], 1024), [2046]);
        assert!(at(&[500, 900], 1024).is_empty() && at(&[], 1024).is_empty());
    }

    #[test]
    fn a_lane_is_found_again_after_others_were_dropped() {
        // Lane 7 leaves the device while the host-parked ones before it are dropped for room: its old index is another lane's, or
        // past the end.
        let mut lanes = vec![3u64, 5, 7, 9];
        let i = place_of(lanes.iter().copied(), 7).unwrap();
        lanes.remove(0);
        assert_ne!(lanes[i], 7);
        assert_eq!(place_of(lanes.iter().copied(), 7), Some(1));
        lanes.truncate(1);
        assert_eq!(place_of(lanes.iter().copied(), 7), None);
    }

    #[test]
    fn interactive_requests_get_their_share_of_the_turns() {
        // KV-2: one interactive decode beside three background ones, rounds of 8 ms: it gets 65% of the time, they a third of the
        // rest each; alone in its class, a class takes everything and saves up nothing meanwhile.
        let run = |n: usize, class: &[Class], prefill: Option<usize>, x: &mut Turns| {
            let mut used = vec![0.0; class.len()];
            let mut vt = vec![0.0; class.len()];
            for _ in 0..n {
                let t: Vec<Turn> = class.iter().zip(&vt).enumerate().map(|(i, (&class, &vt))| Turn { class, vt, prefill: (prefill == Some(i)).then_some((100_000, Duration::ZERO)) }).collect();
                let i = x.next(&t).unwrap();
                let ms = if prefill == Some(i) { 330.0 } else { 8.0 };
                vt[i] += x.charge(class[i], prefill == Some(i), ms);
                used[i] += ms;
            }
            let sum: f64 = used.iter().sum();
            used.into_iter().map(|u| u / sum).collect::<Vec<_>>()
        };
        let (it, bg) = (Class::Interactive, Class::Background);
        let new = || Turns { max: 4, share: 0.65, vt: [0.0; 2], ids: 0, short: Cell::new(false), at_once: false, pace: 4, last: None, merge: 0, side: 2 };
        let u = run(4000, &[bg, it, bg, bg], None, &mut new());
        assert!((u[1] - 0.65).abs() < 0.01 && [0, 2, 3].iter().all(|&i: &usize| (u[i] - 0.35 / 3.0).abs() < 0.01), "{u:?}");
        // A background prefill does not take the interactive decode's share.
        let u = run(4000, &[it, bg], Some(1), &mut new());
        assert!((u[0] - 0.65).abs() < 0.02, "{u:?}");
        // Within a class a prefill gets two thirds beside a decode.
        let u = run(4000, &[it, it], Some(0), &mut new());
        assert!((u[0] - 2.0 / 3.0).abs() < 0.02, "{u:?}");
        // After background work alone, a new interactive request does not make up for time it did not wait.
        let mut x = new();
        run(1000, &[bg], None, &mut x);
        let u = run(1000, &[bg, it], None, &mut x);
        assert!((u[1] - 0.65).abs() < 0.02, "{u:?}");
        assert!(new().next(&[]).is_none());
    }

    #[test]
    fn background_conversations_leave_the_pool_first() {
        // KV-1: (index, last use, background) at request 100: background ones first, oldest first; an interactive one unused for
        // more than PARK_STALE requests counts as background; the interactive ones last.
        assert_eq!(first_out(100, [(0, 90, false), (1, 99, true), (2, 95, true)].into_iter()), Some(2));
        assert_eq!(first_out(100, [(0, 90, false), (1, 95, false)].into_iter()), Some(0));
        assert_eq!(first_out(100, [(0, 100 - PARK_STALE - 1, false), (1, 95, true), (2, 60, false)].into_iter()), Some(0));
        assert_eq!(first_out(100, std::iter::empty()), None);
    }

    #[test]
    fn a_stale_host_copy_never_restores_a_newer_state() {
        // Q4-24 (GPT review, v3.0.459): a host copy queued for version 1 completes only after the conversation was unparked, ran on
        // and was parked again (version 2). The late copy is not restorable for version 2, the new copy only once it completes.
        let old = CopyState::issued(1);
        assert!(!old.restorable(1));
        let new = CopyState::issued(2);
        let old = old.completed();
        assert!(old.restorable(1));
        assert!(!old.restorable(2));
        assert!(!new.restorable(2));
        let new = new.completed();
        assert!(new.restorable(2));
        assert!(!new.restorable(3));
    }

    #[test]
    fn the_stale_then_the_shortest_lane_goes_first() {
        // Q4-23 / Q4-24 (index, last use, held tokens): at clock 100, lane 2 is stale (unused for more than PARK_STALE requests)
        // and goes first though it is the longest; without a stale lane, the shortest goes.
        let c = 100;
        let stale = c - PARK_STALE - 1;
        assert_eq!(first_to_go(c, [(0, 99, 20_000), (1, 98, 9_000), (2, stale, 190_000)].into_iter()), Some(2));
        assert_eq!(first_to_go(c, [(0, 99, 20_000), (1, 98, 9_000), (2, 97, 190_000)].into_iter()), Some(1));
        assert_eq!(first_to_go(c, std::iter::empty()), None);
    }

    #[test]
    fn round_log_is_kept_only_when_recorded() {
        // v3.0.453 (ASTRAL_REQUEST_LOG_ROUNDS): without the switch a round leaves no record; with it, one
        // [c0, drafts, accepted, kept, propose_us, verify_us, lookup] array per round, in order. v3.0.455: lookup rounds are
        // counted either way.
        let t = std::time::Instant::now();
        let mut off = Stats::default();
        log_round(&mut off, 10, vec![1, 2], 1, 1, true, Some(t), Some(t));
        assert!(off.round_log.is_none());
        assert_eq!((off.lookups, off.lookup_accepted), (1, 1));
        let mut on = Stats { round_log: Some(Vec::new()), ..Stats::default() };
        log_round(&mut on, 10, vec![1, 2, 3], 2, 2, false, Some(t), Some(t));
        log_round(&mut on, 13, vec![4], 0, 0, true, Some(t), Some(t));
        let v = round_log_json(on.round_log.as_deref().unwrap());
        assert_eq!(v.as_array().map(Vec::len), Some(2));
        assert_eq!(v[0][0], 10);
        assert_eq!(v[0][1], serde_json::json!([1, 2, 3]));
        assert_eq!((v[0][2].as_u64(), v[0][3].as_u64()), (Some(2), Some(2)));
        assert_eq!((v[1][0].as_u64(), v[1][2].as_u64()), (Some(13), Some(0)));
        assert!(v[1][4].is_u64() && v[1][5].is_u64());
        assert_eq!((v[0][6].as_u64(), v[1][6].as_u64()), (Some(0), Some(1)));
        assert_eq!((on.lookups, on.lookup_accepted), (1, 0));
    }

    #[test]
    fn lookup_proposes_what_followed_the_latest_earlier_occurrence() {
        // v3.0.455 (ASTRAL_Q4_LOOKUP): the last n tokens [1, 2, 3] occur at 0 and 4; the later one proposes what followed it, up
        // to the anchor.
        let mut l = Lookup::new(3, 1, 7, &[1, 2, 3, 4, 1, 2, 3, 5, 1, 2], 64);
        assert_eq!(l.propose(&[3]), Some(vec![5, 1, 2, 3]));
        // At most cap tokens, and the anchor's own n-gram is never its own match.
        let mut l = Lookup::new(2, 1, 3, &[9, 7, 8, 1, 2, 3, 4, 5, 6, 7], 64);
        assert_eq!(l.propose(&[8]), Some(vec![1, 2, 3]));
        let mut l = Lookup::new(3, 1, 7, &[1, 2, 3], 64);
        assert_eq!(l.propose(&[]), None);
        // A run of one token: the n-gram ending just before the anchor proposes one token.
        let mut l = Lookup::new(2, 1, 7, &[0, 7, 7, 7], 64);
        assert_eq!(l.propose(&[7]), Some(vec![7]));
    }

    #[test]
    fn lookup_follows_the_tokens_sent_and_its_minimum() {
        // The output joins the sequence as it is sent; a proposal shorter than min is none.
        let prompt = [5, 6, 1, 2, 3, 4];
        let mut l = Lookup::new(2, 1, 7, &prompt, 64);
        assert_eq!(l.propose(&[9]), None);
        assert_eq!(l.propose(&[9, 1, 2]), Some(vec![3, 4, 9, 1, 2]));
        assert_eq!(l.propose(&[9, 1, 2, 3, 4, 9]), Some(vec![1, 2, 3, 4, 9]));
        let mut l = Lookup::new(2, 4, 7, &prompt, 64);
        assert_eq!(l.propose(&[1, 2, 3, 5, 6]), Some(vec![1, 2, 3, 4, 1, 2, 3]));
        assert_eq!(l.propose(&[1, 2, 3, 5, 6, 7, 8, 7, 8]), None);
    }

    #[test]
    fn lookup_table_stays_half_empty() {
        // Past half the slots new n-grams are left out, and a miss still ends (1024 slots: at most 512 n-grams).
        let prompt: Vec<u32> = (0..4000).collect();
        let mut l = Lookup::new(2, 1, 7, &prompt, 10);
        assert_eq!(l.keys.len(), 8192);
        assert_eq!(l.propose(&[4001]), None);
        assert_eq!(l.used, 3999);
        let mut l = Lookup::new(2, 1, 7, &[], 10);
        let out: Vec<u32> = (0..2000).collect();
        assert_eq!(l.propose(&out), None);
        assert_eq!((l.keys.len(), l.used), (1024, 512));
        let mut more = out.clone();
        more.extend([0, 1]);
        assert_eq!(l.propose(&more), Some(vec![2, 3, 4, 5, 6, 7, 8]));
    }

    #[test]
    fn end_point_is_the_last_launch_boundary_before_the_ask() {
        // Q4-21 (ASTRAL_Q4_REUSE_END): launch boundaries are start + k * tmax; the end point is the last one at least `end`
        // tokens before the prompt's end, and none when that is not past the start.
        use astral_model::qwen4::session::PrefixCache;
        let pc = PrefixCache::with_marks(8192, 4096).with_end(256);
        assert_eq!(pc.end_point(0, 194_815), Some(192_512));
        assert_eq!(pc.end_point(0, 22_796), Some(20_480));
        assert_eq!(pc.end_point(0, 192_600), Some(188_416));
        assert_eq!(pc.end_point(16_384, 23_044), Some(20_480));
        assert_eq!(pc.end_point(0, 4_000), None);
        assert_eq!(pc.end_point(0, 4_352), Some(4_096));
        assert_eq!(pc.end_point(0, 4_351), None);
        assert_eq!(pc.end_point(194_815, 195_200), None);
        assert_eq!(pc.end_point(0, 100), None);
        assert_eq!(PrefixCache::with_marks(8192, 4096).end_point(0, 194_815), None);
        assert_eq!(PrefixCache::with_marks(0, 4096).with_end(256).end_point(0, 194_815), None);
        // ASTRAL_Q4_REUSE_END_IN: exactly 256 before the end for a prefill of at least one launch, the aligned rule below it.
        let pi = PrefixCache::with_marks(8192, 4096).with_end(256).with_end_inner(true);
        assert_eq!(pi.end_point(0, 194_815), Some(194_559));
        assert_eq!(pi.end_point(16_384, 23_044), Some(22_788));
        assert_eq!(pi.end_point(194_815, 198_911), Some(198_655));
        assert_eq!(pi.end_point(194_815, 198_910), None);
        assert_eq!(pi.end_point(194_815, 195_200), None);
        assert_eq!(pi.end_point(0, 8_300), None);
        // ASTRAL_Q4_REUSE_END_IN_MIN: below it the aligned rule.
        let pm = PrefixCache::with_marks(8192, 4096).with_end(256).with_end_inner(true).with_end_inner_min(65_536);
        assert_eq!(pm.end_point(0, 194_815), Some(194_559));
        assert_eq!(pm.end_point(0, 22_796), Some(20_480));
        assert_eq!(pm.end_point(16_384, 23_044), Some(20_480));
    }

    #[test]
    fn a_spent_thinking_budget_ends_the_round_at_its_token() {
        // v3.0.465: the model's tokens in the open reasoning count down; the one that spends the budget is sent and not kept (the
        // closing text is computed after it); a close of the model's own ends the count.
        let run = |budget: usize, acc: &[u32], next: u32| {
            let (tx, rx) = mpsc::channel();
            let (class, marks, queued, yields) = Job::sched(crate::engine::Class::Interactive, &[1]);
            let think = Some(crate::engine::ThinkBudget { budget, close: 77, end: vec![76, 77, 78] });
            let job = Job {
                prompt: vec![1],
                max_tokens: 100,
                stop_ids: vec![99],
                use_draft: true,
                sampling: None,
                top_k: 0,
                cancel: Arc::new(AtomicBool::new(false)),
                halt: Arc::default(),
                tx,
                trace: None,
                class,
                marks,
                queued,
                yields,
                anchors: Vec::new(),
                think,
            };
            let mut st = Stats { think_left: Some(budget), ..Stats::default() };
            let mut fin = None;
            let kept = emit_round(&job, &mut st, acc, next, &mut fin);
            drop(job);
            let sent: Vec<u32> = rx.iter().filter_map(|e| if let Event::Token(t) = e { Some(t) } else { None }).collect();
            (kept, fin, sent, st.think_left, st.think_tokens)
        };
        assert_eq!(run(2, &[1, 2, 3], 4), (1, Some("budget"), vec![1, 2], Some(0), 2));
        assert_eq!(run(4, &[1, 2, 3], 4), (3, Some("budget"), vec![1, 2, 3, 4], Some(0), 4));
        assert_eq!(run(9, &[1, 2, 3], 4), (3, None, vec![1, 2, 3, 4], Some(5), 4));
        assert_eq!(run(2, &[1, 77, 3], 4), (3, None, vec![1, 77, 3, 4], None, 1));
    }

    #[test]
    fn a_halted_request_ends_as_at_a_stop_token() {
        // A stop string found by the client side: nothing more is sent, the round keeps nothing past what was sent, and the end is
        // "stop" even when the client has gone since (the conversation is kept).
        let (tx, rx) = mpsc::channel();
        let mut job = Job::new_for_test(vec![1]);
        (job.tx, job.max_tokens) = (tx, 100);
        let (mut st, mut fin) = (Stats::default(), None);
        assert_eq!((emit_round(&job, &mut st, &[1, 2], 3, &mut fin), fin), (2, None));
        job.halt.store(true, std::sync::atomic::Ordering::Relaxed);
        job.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!((emit_round(&job, &mut st, &[4, 5], 6, &mut fin), fin), (0, Some("stop")));
        assert_eq!(st.tokens, [1, 2, 3]);
        drop(job);
        assert_eq!(rx.iter().count(), 3);
    }

    #[test]
    fn a_round_keeps_only_the_tokens_it_sent() {
        // Q4-21 (HX17): a stop among the accepted drafts ends the request unsent and is not kept (nor the drafts after it); a
        // length end keeps the token that reached it; a round that does not end keeps every accepted draft.
        let run = |max_tokens: usize, acc: &[u32], next: u32| {
            let (tx, rx) = mpsc::channel();
            let (class, marks, queued, yields) = Job::sched(crate::engine::Class::Interactive, &[1]);
            let job = Job {
                prompt: vec![1],
                max_tokens,
                stop_ids: vec![99],
                use_draft: true,
                sampling: None,
                top_k: 0,
                cancel: Arc::new(AtomicBool::new(false)),
                halt: Arc::default(),
                tx,
                trace: None,
                class,
                marks,
                queued,
                yields,
                anchors: Vec::new(),
                think: None,
            };
            let (mut st, mut fin) = (Stats::default(), None);
            let kept = emit_round(&job, &mut st, acc, next, &mut fin);
            drop(job);
            let sent: Vec<u32> = rx.iter().filter_map(|e| if let Event::Token(t) = e { Some(t) } else { None }).collect();
            (kept, fin, sent)
        };
        assert_eq!(run(100, &[1, 2, 99, 4], 5), (2, Some("stop"), vec![1, 2]));
        assert_eq!(run(100, &[1, 2], 99), (2, Some("stop"), vec![1, 2]));
        assert_eq!(run(2, &[1, 2, 3], 4), (2, Some("length"), vec![1, 2]));
        assert_eq!(run(100, &[1, 2, 3], 4), (3, None, vec![1, 2, 3, 4]));
        assert_eq!(run(100, &[], 99), (0, Some("stop"), vec![]));
    }

    /// The token at `pos` drawn from a whole logits row (the plain sampled path).
    fn sample(l: &[f32], temp: f32, top_p: f32, top_k: u32, seed: u64, pos: u64) -> u32 {
        let sp = Sampling { temp, top_p, top_k, seed };
        let (w, mass) = sp.dist(host_cands(l, sp.span()));
        pick(&w, unit(seed, pos) * mass)
    }

    #[test]
    fn draws_are_fixed_by_seed_and_position() {
        let l: Vec<f32> = (0..2000).map(|i| ((i * 7919) % 113) as f32 / 10.0).collect();
        for pos in [0u64, 1, 77, 1 << 40] {
            assert_eq!(sample(&l, 0.8, 0.9, 0, 5, pos), sample(&l, 0.8, 0.9, 0, 5, pos));
        }
        let a: Vec<u32> = (0..64).map(|p| sample(&l, 1.0, 1.0, 0, 5, p)).collect();
        let b: Vec<u32> = (0..64).map(|p| sample(&l, 1.0, 1.0, 0, 6, p)).collect();
        assert_ne!(a, b);
        assert!((0..10_000).map(|p| unit(3, p)).all(|u| (0.0..1.0).contains(&u)));
    }

    #[test]
    fn top_p_keeps_the_smallest_likely_set() {
        // p(3) = 0.731 and p(9) = 0.269 at temperature 1; the other 4094 tokens hold about 1e-11 together.
        let mut l = vec![-20.0f32; 4096];
        l[3] = 6.0;
        l[9] = 5.0;
        assert!((0..500).all(|p| sample(&l, 1.0, 0.7, 0, 1, p) == 3));
        let picks: Vec<u32> = (0..500).map(|p| sample(&l, 1.0, 0.9, 0, 1, p)).collect();
        assert!(picks.contains(&3) && picks.contains(&9) && picks.iter().all(|&t| t == 3 || t == 9));
        // At temperature 3 the rest holds about 0.29: top_p 1 gives other tokens too.
        let picks: Vec<u32> = (0..2000).map(|p| sample(&l, 3.0, 1.0, 0, 1, p)).collect();
        assert!(picks.iter().any(|&t| t != 3 && t != 9));
    }

    #[test]
    fn top_k_comes_before_top_p() {
        // Q4-21 (audit F4): weights 4, 3, 2, 1 (ids 10..13). top_k 2 keeps 10 and 11 only, whatever top_p; top_p 0.5 of the
        // top-2 mass (7) needs 10 alone (4 >= 3.5).
        let mut l = vec![f32::NEG_INFINITY; 64];
        for (i, w) in [(10usize, 4.0f32), (11, 3.0), (12, 2.0), (13, 1.0)] {
            l[i] = w.ln();
        }
        let picks: Vec<u32> = (0..4000).map(|p| sample(&l, 1.0, 1.0, 2, 9, p)).collect();
        assert!(picks.iter().all(|&t| t == 10 || t == 11) && picks.contains(&11));
        let n10 = picks.iter().filter(|&&t| t == 10).count() as f64 / 4000.0;
        assert!((n10 - 4.0 / 7.0).abs() < 0.03, "{n10}");
        assert!((0..500).all(|p| sample(&l, 1.0, 0.5, 2, 9, p) == 10));
        assert!((0..4000).map(|p| sample(&l, 1.0, 1.0, 0, 9, p)).any(|t| t == 13));
    }

    #[test]
    fn candidates_stop_at_the_span() {
        // Tokens more than 20 nats (at temperature 1) below the largest are never drawn; at temperature 2 the span is 40.
        let mut l = vec![-30.0f32; 100];
        l[1] = 0.0;
        l[2] = -19.5;
        l[3] = f32::NAN;
        l[4] = f32::INFINITY;
        let (m, c) = host_cands(&l, 20.0);
        assert_eq!(m, 0.0);
        let mut ids: Vec<u32> = c.iter().map(|p| p.0).collect();
        ids.sort_unstable();
        assert_eq!(ids, [1, 2]);
        assert_eq!(host_cands(&l, 40.0).1.len(), 99 - 1);
        assert_eq!(host_cands(&[f32::NAN, f32::NEG_INFINITY], 20.0).1.len(), 0);
    }

    #[test]
    fn non_finite_logits_are_never_drawn() {
        let mut l = vec![f32::NEG_INFINITY; 300];
        l[7] = 1.0;
        l[8] = f32::NAN;
        assert!((0..100).all(|p| sample(&l, 1.5, 1.0, 0, 2, p) == 7));
        assert!((0..100).all(|p| sample(&l, 1.5, 0.5, 0, 2, p) == 7));
    }

    #[test]
    fn speculative_draws_follow_the_target() {
        // Q4-21 (ASTRAL_Q4_SPEC_SAMPLE): accept the draft's token with its target probability, else draw from the rest: each
        // outcome's frequency over 200,000 positions is the target's within 5 standard deviations, for a likely, an unlikely
        // and an impossible draft token.
        let w = [(5u32, 0.5f64), (6, 0.3), (7, 0.15), (8, 0.05)];
        let n = 200_000u64;
        for d in [5u32, 8, 99] {
            let mut count = [0u64; 4];
            let mut accepted = 0u64;
            for pos in 0..n {
                let t = match judge(&w, 1.0, d, 17, pos) {
                    None => {
                        accepted += 1;
                        d
                    }
                    Some(x) => {
                        assert_ne!(x, d);
                        x
                    }
                };
                count[w.iter().position(|p| p.0 == t).expect("a target token")] += 1;
            }
            for (k, &(_, p)) in w.iter().enumerate() {
                let f = count[k] as f64 / n as f64;
                assert!((f - p).abs() < 5.0 * (p * (1.0 - p) / n as f64).sqrt(), "draft {d}: token {k} {f} vs {p}");
            }
            let pd = w.iter().find(|p| p.0 == d).map_or(0.0, |p| p.1);
            assert!((accepted as f64 / n as f64 - pd).abs() < 0.01, "draft {d}: accepted {accepted}");
        }
    }

    #[test]
    fn drawn_drafts_leave_the_targets_distribution() {
        // ASTRAL_Q4_DRAFT_TEMP: the draft draws from q, which misses one of the target's tokens and has one the target never gives; each
        // outcome's frequency is the target's within 5 standard deviations, and the accepted share is the sum of min(p, q).
        let w = [(5u32, 1.0f64), (6, 0.6), (7, 0.3), (8, 0.1)];
        let sp = Sampling { temp: 1.0, top_p: 1.0, top_k: 0, seed: 23 };
        let n = 200_000u64;
        for q in [[(5u32, 0.2f64), (6, 0.5), (8, 0.1), (99, 0.2)], [(99, 0.7), (98, 0.3), (97, 0.0), (5, 0.0)], [(5, 0.5), (6, 0.3), (7, 0.15), (8, 0.05)]] {
            let (mut count, mut accepted) = ([0u64; 4], 0u64);
            for pos in 0..n {
                let d = pick(&q, f64::from(sp.draw(0.5, pos - pos % 7).u[(pos % 7) as usize]));
                let t = judge_drawn(&w, 2.0, d, &q, sp.seed, pos - pos % 7 + 1 + pos % 7).unwrap_or_else(|| {
                    accepted += 1;
                    d
                });
                count[w.iter().position(|p| p.0 == t).expect("a target token")] += 1;
            }
            for (k, &(_, p)) in w.iter().enumerate() {
                let (f, p) = (count[k] as f64 / n as f64, p / 2.0);
                assert!((f - p).abs() < 5.0 * (p * (1.0 - p) / n as f64).sqrt(), "token {k}: {f} vs {p}");
            }
            let both: f64 = w.iter().map(|&(i, p)| q.iter().find(|q| q.0 == i).map_or(0.0, |q| q.1.min(p / 2.0))).sum();
            assert!((accepted as f64 / n as f64 - both).abs() < 0.01, "accepted {accepted} vs {both}");
        }
    }

    #[test]
    fn rows_of_a_shared_proposal() {
        assert_eq!(block_rows(6, &[(true, 0.77), (false, 0.77)]), [4, 2]);
        assert_eq!(block_rows(5, &[(true, 0.77), (false, 0.77), (false, 0.77)]), [3, 1, 1]);
        assert_eq!(block_rows(4, &[(false, 0.5), (false, 0.5), (false, 0.5), (false, 0.5)]), [1; 4]);
        assert_eq!(block_rows(3, &[(false, 0.9), (false, 0.3)]), [3, 0]);
        assert!(block_rows(3, &[]).is_empty());
    }

    #[test]
    fn rows_of_a_merged_verify() {
        let (a, b, c) = ([0.9f32, 0.8, 0.5, 0.2], [0.95f32, 0.4], [0.7f32]);
        // Every anchor first, then the interactive one's drafts, then the likeliest of the others.
        assert_eq!(share_rows(8, &[(true, &a[..]), (false, &b[..]), (false, &c[..])]), [4, 1, 0]);
        assert_eq!(share_rows(4, &[(true, &a[..]), (false, &b[..]), (false, &c[..])]), [1, 0, 0]);
        assert_eq!(share_rows(6, &[(false, &a[..]), (false, &b[..]), (false, &c[..])]), [2, 1, 0]);
        assert_eq!(share_rows(8, &[(false, &c[..]), (false, &[])]), [1, 0]);
    }

    /// Drives `Prefill` across every launch without a GPU session and returns the exact `left` reported before each launch.
    fn trace_prefill_left(prompt_len: usize, start: usize, anchors: Vec<usize>, pc: Option<PrefixCache>, tmax: usize) -> Vec<usize> {
        let mut job = Job::new_for_test(vec![1u32; prompt_len]);
        job.anchors = anchors.clone();
        let mut pf = Prefill { anchors, next: 0, start, run: None, rest: false, endp: None, t0: Instant::now() };
        let mut seen = Vec::new();
        loop {
            seen.push(pf.left(job.prompt.len()));
            let mut run = match pf.run.take() {
                Some(r) => r,
                None => {
                    let (range, marks) = pf.next_segment(&pc, &job);
                    PrefillRun::plan(&job.prompt[range], &marks, tmax, pf.start).unwrap()
                }
            };
            run.advance().unwrap();
            if !run.is_done() {
                pf.run = Some(run);
                continue;
            }
            if pf.rest {
                break;
            }
            if let Some(&a) = pf.anchors.get(pf.next) {
                pf.start = a;
            }
        }
        seen
    }

    #[test]
    fn prefill_left_is_exact_across_non_aligned_anchors_and_restores_preemption() {
        // Production tmax = 4096 with two non-aligned system anchors on a 14000-token prompt.
        let lefts = trace_prefill_left(14_000, 0, vec![1_500, 3_200], None, 4_096);
        assert_eq!(lefts, vec![14_000, 12_500, 10_800, 6_704, 2_608]);

        // Before launch 3 (rest starting at 3200), 10800 tokens remain (>= YIELD_MIN = 8192):
        // a short interactive request (cost 500) must preempt it (500 * 4 < 10800).
        // Under the old `first + launches * tmax` estimate, launch 3 saw `14000 - 2 * 4096 = 5808 < 8192` and refused to yield.
        let cur = engine::Waiting { class: Class::Interactive, cost: 14_000, waited: Duration::ZERO };
        let short = [engine::Waiting { class: Class::Interactive, cost: 500, waited: Duration::ZERO }];
        assert!(engine::yields_to(&cur, lefts[2], 0, &short));
        let old_estimate = 14_000usize.saturating_sub(2 * 4_096);
        assert!(!engine::yields_to(&cur, old_estimate, 0, &short));
    }

    #[test]
    fn prefill_left_is_exact_across_multi_chunk_anchors() {
        // Anchor at 5000 splits into launches of 4096 and 904; subsequent rest starts at 5000.
        let lefts = trace_prefill_left(18_000, 0, vec![5_000], None, 4_096);
        assert_eq!(lefts, vec![18_000, 13_904, 13_000, 8_904, 4_808, 712]);
    }

    #[test]
    fn prefill_left_is_exact_across_unaligned_endp_mark() {
        // ASTRAL_Q4_REUSE_END_IN: endp at 14000 - 256 = 13744 splits rest (3200..14000) into
        // chunks of 4096, 4096, 2352 (to endp), and 256 (tail after endp) with zero drift.
        let pc = PrefixCache::with_marks(8_192, 4_096).with_end(256).with_end_inner(true);
        let lefts = trace_prefill_left(14_000, 0, vec![1_500, 3_200], Some(pc), 4_096);
        assert_eq!(lefts, vec![14_000, 12_500, 10_800, 6_704, 2_608, 256]);
    }

    #[test]
    fn prefill_left_is_exact_with_prefix_reuse_and_skipped_anchors() {
        // Prefix reuse starts at 2000; anchor 1500 <= 2000 is skipped, anchor 3500 is prefilled in one 1500-token launch.
        let lefts = trace_prefill_left(16_000, 2_000, vec![1_500, 3_500], None, 4_096);
        assert_eq!(lefts, vec![14_000, 12_500, 8_404, 4_308, 212]);
    }

    #[test]
    fn host_partial_selection_and_zero_alloc_judge_match_full_sort() {
        // Original full-scan + full-sort distribution reference.
        let ref_dist = |l: &[f32], sp: &Sampling| -> (Vec<(u32, f64)>, f64) {
            let m = l.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
            let mut c: Vec<(u32, f32)> = if m.is_finite() {
                let lo = m - sp.span();
                l.iter().enumerate().filter(|(_, x)| x.is_finite() && **x >= lo).map(|(i, &x)| (i as u32, x)).collect()
            } else {
                Vec::new()
            };
            c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            if sp.top_k > 0 {
                c.truncate(sp.top_k as usize);
            }
            let inv = 1.0 / f64::from(sp.temp);
            let mut w: Vec<(u32, f64)> = c.into_iter().map(|(i, x)| (i, ((f64::from(x) - f64::from(m)) * inv).exp())).collect();
            let total: f64 = w.iter().map(|p| p.1).sum();
            if sp.top_p < 1.0 {
                let goal = f64::from(sp.top_p) * total;
                let mut acc = 0.0;
                if let Some(k) = w.iter().position(|p| {
                    acc += p.1;
                    acc >= goal
                }) {
                    w.truncate(k + 1);
                }
            }
            let mass = w.iter().map(|p| p.1).sum();
            (w, mass)
        };
        let ref_judge = |w: &[(u32, f64)], mass: f64, d: u32, seed: u64, pos: u64| -> Option<u32> {
            let pd = w.iter().find(|p| p.0 == d).map_or(0.0, |p| p.1);
            if unit(seed ^ ACCEPT_SALT, pos) * mass < pd {
                return None;
            }
            let rest: Vec<(u32, f64)> = w.iter().copied().filter(|p| p.0 != d).collect();
            if rest.is_empty() {
                return Some(d);
            }
            let rm: f64 = rest.iter().map(|p| p.1).sum();
            Some(pick(&rest, unit(seed, pos) * rm))
        };

        // 1. Heavy ties across top_k boundary, signed zeros (-0.0 vs +0.0), and non-finite values.
        let mut tied = vec![-0.0f32; 128];
        for i in (0..128).step_by(3) {
            tied[i] = 0.0;
        }
        tied[5] = f32::NAN;
        tied[17] = f32::INFINITY;
        tied[19] = f32::NEG_INFINITY;
        tied[42] = 1.5;
        tied[99] = 1.5;
        tied[100] = 1.5;

        // 2. All non-finite values.
        let non_finite = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];

        // 3. Single finite value (tests judge when rest is empty).
        let single = vec![f32::NEG_INFINITY, f32::NAN, 3.25, f32::INFINITY];

        // 4. Dense pseudo-random row larger than SAMPLE_CAP with interspersed NaN/inf and ties.
        let mut dense: Vec<f32> = (0..(SAMPLE_CAP + 512)).map(|i| (((i * 2654435761) >> 16) % 257) as f32 * 0.125 - 16.0).collect();
        dense[0] = f32::NAN;
        dense[7] = f32::INFINITY;
        dense[13] = f32::NEG_INFINITY;

        // 5. Strictly ascending logits (worst case for bounded min-heap).
        let ascending: Vec<f32> = (0..256).map(|i| i as f32 * 0.25 - 30.0).collect();

        let rows: [&[f32]; 5] = [&tied, &non_finite, &single, &dense, &ascending];
        let mut scratch = SampleScratch::default();

        for (ri, row) in rows.iter().enumerate() {
            for &top_k in &[0u32, 1, 20, 40, SAMPLE_CAP as u32, SAMPLE_CAP as u32 + 5] {
                for &(temp, top_p) in &[(0.7f32, 0.9f32), (1.0, 0.95), (1.0, 1.0), (2.0, 0.8)] {
                    let sp = Sampling { temp, top_p, top_k, seed: 42 + ri as u64 };
                    let (rw, rmass) = ref_dist(row, &sp);
                    let m = host_cands_into(row, sp.span(), sp.top_k as usize, &mut scratch.cands);
                    let mass = sp.dist_into(m, &mut scratch.cands, &mut scratch.weights);
                    assert_eq!(scratch.weights, rw, "row {ri} top_k={top_k} temp={temp} top_p={top_p}");
                    assert_eq!(mass.to_bits(), rmass.to_bits(), "row {ri} top_k={top_k} temp={temp} top_p={top_p}");
                    for pos in 0..16u64 {
                        assert_eq!(pick(&scratch.weights, unit(sp.seed, pos) * mass), pick(&rw, unit(sp.seed, pos) * rmass));
                        let drafts = [0u32, 2, rw.first().map_or(0, |p| p.0), rw.last().map_or(0, |p| p.0), 999_999];
                        for d in drafts {
                            assert_eq!(judge(&scratch.weights, mass, d, sp.seed, pos), ref_judge(&rw, rmass, d, sp.seed, pos));
                        }
                    }
                }
            }
        }
    }
}
