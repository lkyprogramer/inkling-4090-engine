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
    activate, admit, back_from_host, begin, end_turns, index, level, move_along, prepare, reap_failed_copies, round_room, runs, settle_aside, settle_left, spaced, write_ahead, HostTier, Kept, Park,
    Place, ROWS_AHEAD, ROWS_ROUND,
};
use serde_json::json;
use std::cell::Cell;
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod residency;
mod shelf;
#[cfg(test)]
mod sim;

mod rounds;
mod sampling;
mod stats;
mod turns;
use rounds::*;
use sampling::*;
use stats::*;
use turns::*;

#[derive(Debug, Clone, PartialEq, Eq)]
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
        let pool = self.park.iter().flat_map(|p| p.pool.values()).flat_map(|e| &e.marks);
        self.known.iter().flatten().chain(pool).copied().collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParkSettings {
    pub(crate) mib: usize,
    pub(crate) min: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HostParkSettings {
    pub(crate) mib: usize,
    pub(crate) floor: usize,
    pub(crate) idle: usize,
    pub(crate) ttl: usize,
    pub(crate) ahead: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PrefixPoolSettings {
    pub(crate) max: usize,
    pub(crate) min: usize,
    pub(crate) first: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Qwen4RuntimeSettings {
    pub(crate) block: usize,
    pub(crate) kvpool: usize,
    pub(crate) pool_states: usize,
    pub(crate) pool_warm: usize,
    pub(crate) sessions: usize,
    pub(crate) share: usize,
    pub(crate) pace: usize,
    pub(crate) merge: usize,
    pub(crate) side: usize,
    pub(crate) reuse: bool,
    pub(crate) every: usize,
    pub(crate) tails: usize,
    pub(crate) flag_in: bool,
    pub(crate) in_min: usize,
    pub(crate) end: usize,
    pub(crate) spec_lead: usize,
    pub(crate) park: Option<ParkSettings>,
    pub(crate) host_park: Option<HostParkSettings>,
    pub(crate) prefix_pool: Option<PrefixPoolSettings>,
    pub(crate) lookup: Option<(usize, usize)>,
    pub(crate) draft_temp: Option<f32>,
}

/// Pure pre-GPU validation of draft `config.json` and `ASTRAL_Q4_*` runtime settings.
pub(crate) fn validate_config(cfg: &Qwen4Config) -> Result<Qwen4RuntimeSettings> {
    validate_config_with(cfg, astral_core::settings::var_os)
}

pub(crate) fn validate_config_with(cfg: &Qwen4Config, get_os: impl Fn(&str) -> Option<std::ffi::OsString>) -> Result<Qwen4RuntimeSettings> {
    let flag = |k: &str| get_os(k).is_some_and(|v| v == "1");
    let var = |k: &str| get_os(k).and_then(|v| v.into_string().ok());
    let num = |name: &str, default: usize| -> Result<usize> {
        match var(name) {
            None => Ok(default),
            Some(x) => x.parse::<usize>().map_err(|_| AstralError::Invalid(format!("{name}={x}: a number"))),
        }
    };
    let block = match &cfg.draft {
        Some(d) => {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("config.json"))?).map_err(|e| AstralError::Invalid(format!("draft config: {e}")))?;
            DraftSpec::from_value(&v)?.block
        }
        None => 1,
    };
    let reuse = flag("ASTRAL_Q4_REUSE");
    if cfg.looped.is_some() && (cfg.draft.is_some() || reuse) {
        return Err(AstralError::Invalid("a looped plan takes no draft and no ASTRAL_Q4_REUSE".into()));
    }
    // KV-1 (ASTRAL_Q4_KVPOOL=<MiB>, with PARK and HOST_PARK; ASTRAL_Q4_KVPOOL_STATES=<n>, default 6; _WARM=<n>, default 3): the
    // conversations' states share one pool of device memory (PARK then only turns parking on); at most n states at a time, _WARM of
    // them (beside the first) with their graphs captured at start.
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
    if sessions > 1 && (kvpool == 0 || sessions > 4 || pool_states < sessions + 2 || !(50..=90).contains(&share) || !reuse) {
        return Err(AstralError::Invalid("ASTRAL_Q4_SESSIONS takes 2..=4 with ASTRAL_Q4_KVPOOL (two states more than sessions) and ASTRAL_Q4_REUSE=1; _SHARE 50..=90".into()));
    }
    // KV-3 (ASTRAL_Q4_MERGE=<rows>, 2..=8, default off, with SESSIONS and ASTRAL_Q4_LAZY=1): the decoding requests' rounds go into one
    // verify of up to that many rows; ASTRAL_Q4_MERGE_SIDE=<n> (1..=3, default 2): how many background ones beside an interactive one.
    let (merge, side) = (num("ASTRAL_Q4_MERGE", 0)?, num("ASTRAL_Q4_MERGE_SIDE", 2)?);
    if merge > 0 && (sessions < 2 || !(2..=8).contains(&merge) || !(1..=3).contains(&side) || !flag("ASTRAL_Q4_LAZY")) {
        return Err(AstralError::Invalid("ASTRAL_Q4_MERGE takes 2..=8 with ASTRAL_Q4_SESSIONS and ASTRAL_Q4_LAZY=1; _SIDE 1..=3".into()));
    }
    // Q4-21 (ASTRAL_Q4_REUSE_CK=<tokens>, with REUSE): host checkpoints every so many prompt positions, a multiple of tmax so
    // that a prefill split at them takes the launches of an unsplit one.
    let every = match var("ASTRAL_Q4_REUSE_CK") {
        None => 0,
        Some(v) => {
            v.parse::<usize>().ok().filter(|&e| cfg.tmax > 0 && e.is_multiple_of(cfg.tmax)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_CK={v}: a multiple of tmax {}", cfg.tmax)))?
        }
    };
    // Q4-21 (ASTRAL_Q4_REUSE_TAIL=<n>, with REUSE_CK; audit F5): also a host mark at each of the last n prompt ends.
    let tails = match var("ASTRAL_Q4_REUSE_TAIL") {
        None => 0,
        Some(v) => v.parse::<usize>().ok().filter(|&n| n <= 8 && (n == 0 || every > 0)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_TAIL={v}: 0..=8, with ASTRAL_Q4_REUSE_CK")))?,
    };
    // Q4-21 (ASTRAL_Q4_REUSE_END=<tokens>, with REUSE_CK): also a host mark at the last launch boundary at least so many
    // tokens before each prompt's end (the newest END_MARKS kept).
    // Q4-21 (ASTRAL_Q4_REUSE_END_IN=1): a long prefill's end mark exactly REUSE_END tokens before the end, inside a launch.
    let flag_in = flag("ASTRAL_Q4_REUSE_END_IN");
    // Q4-21 (ASTRAL_Q4_REUSE_END_IN_MIN=<tokens>): only prefills of at least so many tokens (the split costs about a launch).
    let in_min = match var("ASTRAL_Q4_REUSE_END_IN_MIN") {
        None => 0,
        Some(v) => v.parse::<usize>().map_err(|_| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_END_IN_MIN={v}: tokens")))?,
    };
    let end = match var("ASTRAL_Q4_REUSE_END") {
        None => 0,
        Some(v) => v.parse::<usize>().ok().filter(|&n| n == 0 || every > 0).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_END={v}: tokens, with ASTRAL_Q4_REUSE_CK")))?,
    };
    let spec_lead = match var("ASTRAL_Q4_SPEC_SAMPLE_LEAD") {
        None => 4,
        Some(v) => v.parse::<usize>().ok().filter(|&n| n <= 64).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_SPEC_SAMPLE_LEAD={v}: 0..=64")))?,
    };
    // Q4-23 (ASTRAL_Q4_PARK=<MiB>, with REUSE; ASTRAL_Q4_PARK_MIN=<tokens>): parked conversations on the device.
    let park = match var("ASTRAL_Q4_PARK") {
        None => None,
        Some(v) => {
            let mib = v.parse::<usize>().map_err(|_| AstralError::Invalid(format!("ASTRAL_Q4_PARK={v}: MiB")))?;
            if !reuse {
                return Err(AstralError::Invalid("ASTRAL_Q4_PARK takes ASTRAL_Q4_REUSE=1".into()));
            }
            let min = match var("ASTRAL_Q4_PARK_MIN") {
                None => 8192,
                Some(m) => m.parse::<usize>().ok().filter(|&m| m > 0).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_PARK_MIN={m}: tokens")))?,
            };
            (mib > 0).then_some(ParkSettings { mib, min })
        }
    };
    // Q4-24 (ASTRAL_Q4_HOST_PARK=<MiB>, with PARK; ASTRAL_Q4_HOST_PARK_FLOOR=<MiB>, ASTRAL_Q4_HOST_PARK_IDLE / _TTL=<s>): parked
    // conversations in page-locked host memory below the device ones, taken as needed.
    let host_park = match var("ASTRAL_Q4_HOST_PARK") {
        None => None,
        Some(v) => {
            let mib = v.parse::<usize>().map_err(|_| AstralError::Invalid(format!("ASTRAL_Q4_HOST_PARK={v}: MiB")))?;
            let (floor, idle, ttl) = (num("ASTRAL_Q4_HOST_PARK_FLOOR", 4096)?, num("ASTRAL_Q4_HOST_PARK_IDLE", 600)?, num("ASTRAL_Q4_HOST_PARK_TTL", 7200)?);
            if mib > 0 {
                if park.is_none() {
                    return Err(AstralError::Invalid("ASTRAL_Q4_HOST_PARK takes ASTRAL_Q4_PARK".into()));
                }
                Some(HostParkSettings { mib, floor, idle, ttl, ahead: flag("ASTRAL_Q4_HOST_PARK_AHEAD") })
            } else {
                None
            }
        }
    };
    // Q4-26 (ASTRAL_Q4_PREFIX_POOL=<n>, with the host tier; ASTRAL_Q4_PREFIX_MIN=<tokens>): shared prefixes.
    let prefix_pool = match var("ASTRAL_Q4_PREFIX_POOL") {
        None => None,
        Some(v) => {
            let n = v.parse::<usize>().map_err(|_| AstralError::Invalid(format!("ASTRAL_Q4_PREFIX_POOL={v}: prefixes")))?;
            if n > 0 {
                if host_park.is_none() {
                    return Err(AstralError::Invalid("ASTRAL_Q4_PREFIX_POOL takes ASTRAL_Q4_HOST_PARK".into()));
                }
                let min = match var("ASTRAL_Q4_PREFIX_MIN") {
                    None => 1024,
                    Some(m) => m.parse::<usize>().ok().filter(|&m| m > 0).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_PREFIX_MIN={m}: tokens")))?,
                };
                Some(PrefixPoolSettings { max: n, min, first: flag("ASTRAL_Q4_PREFIX_FIRST") })
            } else {
                None
            }
        }
    };
    let lookup = match var("ASTRAL_Q4_LOOKUP") {
        None => None,
        Some(v) => {
            let n = v.parse::<usize>().ok().filter(|n| (2..=64).contains(n)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_LOOKUP={v}: 2..=64 tokens")))?;
            if cfg.draft.is_none() || block < 2 {
                return Err(AstralError::Invalid("ASTRAL_Q4_LOOKUP takes a draft (its rounds verify the proposals)".into()));
            }
            let min = match var("ASTRAL_Q4_LOOKUP_MIN") {
                None => 1,
                Some(m) => m.parse::<usize>().ok().filter(|m| (1..block).contains(m)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_LOOKUP_MIN={m}: 1..={}", block - 1)))?,
            };
            Some((n, min))
        }
    };
    let draft_temp = match var("ASTRAL_Q4_DRAFT_TEMP") {
        None => None,
        Some(v) => {
            let r = v.parse::<f32>().ok().filter(|r| (0.05..=2.0).contains(r)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_DRAFT_TEMP={v}: 0.05..=2.0")))?;
            if cfg.draft.is_none() || cfg.looped.is_some() || kvpool == 0 || !flag("ASTRAL_Q4_LAZY") || !flag("ASTRAL_Q4_LAZY_DRAFT") {
                return Err(AstralError::Invalid("ASTRAL_Q4_DRAFT_TEMP takes ASTRAL_Q4_LAZY_DRAFT".into()));
            }
            Some(r)
        }
    };
    Ok(Qwen4RuntimeSettings {
        block,
        kvpool,
        pool_states,
        pool_warm,
        sessions,
        share,
        pace,
        merge,
        side,
        reuse,
        every,
        tails,
        flag_in,
        in_min,
        end,
        spec_lead,
        park,
        host_park,
        prefix_pool,
        lookup,
        draft_temp,
    })
}

/// Loads the model on a new engine thread and returns once it is ready to serve.
pub fn start(cfg: Qwen4Config) -> Result<Arc<Engine>> {
    let settings = validate_config(&cfg)?;
    astral_model::qwen4::session::preflight_head(&cfg.dir, cfg.draft.as_deref())?;
    astral_model::qwen4::session::preflight_experts(&cfg.dir)?;
    Engine::start_with(
        cfg.queue,
        move || {
            let b = load(&cfg, settings)?;
            // Warm-up prefills belong to the worker, before its first request.
            let _ = astral_model::qwen4::session::take_host_rows();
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
    // Returning drops the receiver, closing admission and waking pending handlers.
    if let Err(e) = b.s.check_kv_range() {
        eprintln!("astral: stopping worker: {e}");
        return Err(std::sync::mpsc::RecvError);
    }
    let busy = b.park.as_ref().is_some_and(Park::busy);
    let job = rx.recv_timeout(Duration::from_secs(if busy { 1 } else { 60 }))?;
    if let (None, Some(p)) = (&job, b.park.as_mut()) {
        p.upkeep(false);
        p.tidy();
    }
    Ok(job)
}

fn load(cfg: &Qwen4Config, settings: Qwen4RuntimeSettings) -> Result<Backend> {
    let Qwen4RuntimeSettings {
        block,
        kvpool,
        pool_states,
        pool_warm,
        sessions,
        share,
        pace,
        merge,
        side,
        reuse,
        every,
        tails,
        flag_in,
        in_min,
        end,
        spec_lead,
        park: park_cfg,
        host_park: host_park_cfg,
        prefix_pool: prefix_pool_cfg,
        lookup,
        draft_temp,
    } = settings;
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let t = Instant::now();
    let w = Weights::load(&ctx, &cfg.dir, |_| {})?;
    eprintln!("astral: loaded {:.2} GB of Qwen4 weights in {:.1} s (dense {}; experts {})", w.bytes as f64 / 1e9, t.elapsed().as_secs_f64(), w.dense, w.experts);
    let capacity = cfg.ctx.next_multiple_of(w.spec.qsa.compress);
    let mut s = match &cfg.looped {
        None => Session::new(&ctx, w, capacity, cfg.tmax, block)?,
        Some((d, passes)) => {
            let lr = astral_model::qwen4::loop_ref::LoopRef::open(d)?;
            let t = passes.unwrap_or(lr.cfg.num_passes);
            let lw = astral_model::qwen4::session::LoopWeights::upload_with(&ctx, &lr, t, Default::default())?;
            eprintln!("astral: looped plan {} at {t} passes", d.display());
            Session::new_looped(&ctx, w, lw, capacity, cfg.tmax, block, astral_model::qwen4::memory::INDEXER_SCORE_BYTES)?
        }
    };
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
    let mut pc = reuse.then(|| PrefixCache::with_marks(every, cfg.tmax).with_tails(tails).with_end(end).with_end_inner(flag_in).with_end_inner_min(in_min).with_cap(sessions > 1));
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
    let flag = |k: &str| astral_core::settings::var_os(k).is_some_and(|v| v == "1");
    // Q4-21 (ASTRAL_Q4_PLE_WARM=1; P-E): the embedding and PLE tables read into the page cache before the first request (their
    // rows are read from the files at every prefill; rows the cache lost to the load were disk reads in the first requests).
    if flag("ASTRAL_Q4_PLE_WARM") {
        let t0 = std::time::Instant::now();
        let n = s.warm_host_tables(4)?;
        eprintln!("astral: embedding and PLE tables read ({:.2} GiB in {:.1} s)", n as f64 / f64::from(1u32 << 30), t0.elapsed().as_secs_f64());
    }
    // ASTRAL_Q4_ROW_MAP (default on; set ASTRAL_Q4_ROW_MAP=0 to disable): map the embedding and PLE tables read-only
    // for prefill and decode row gathers, falling back to parallel TensorLoc pread if mmap fails.
    if row_map_enabled(astral_core::settings::var_os("ASTRAL_Q4_ROW_MAP").as_deref()) {
        let t0 = std::time::Instant::now();
        match s.map_host_tables() {
            Ok(ok) => eprintln!("astral: embedding and PLE tables mapped in {:.1} s{}", t0.elapsed().as_secs_f64(), if ok { "" } else { " (their pages not ahead)" }),
            Err(e) => eprintln!("astral: warning: embedding and PLE tables not mapped ({e}); falling back to parallel pread"),
        }
    }
    // Q4-24 (ASTRAL_Q4_DROP_LOAD_CACHE=1): the page cache of the files read only at load (their weights are on the device now: the
    // model's shards outside the host tables, the GGUF experts, the overlay, the draft) goes back to free memory, which the host
    // tier takes its chunks from; the host tables' ranges stay cached. The next start reads those files from disk again.
    if flag("ASTRAL_Q4_DROP_LOAD_CACHE") {
        let t0 = std::time::Instant::now();
        let keep = s.host_table_ranges();
        let mut roots: Vec<PathBuf> = vec![cfg.dir.clone()];
        roots.extend(cfg.draft.iter().cloned());
        roots.extend(astral_core::settings::var_os("ASTRAL_Q4_OVERLAY").map(PathBuf::from));
        let gguf_dir = astral_core::settings::var_os("ASTRAL_Q4_EXPERTS_GGUF").and_then(|g| PathBuf::from(g).parent().map(PathBuf::from));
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
    let mut park = park_cfg.map(|ParkSettings { mib, min }| {
        eprintln!("astral: parking up to {mib} MiB of conversations (those that leave at least {min} tokens)");
        Park {
            lanes: Default::default(),
            budget: if kvpool > 0 { kvpool } else { mib << 20 },
            min,
            clock: 0,
            host: None,
            moves: (0, 0),
            split_ms: (0.0, 0.0),
            retiring: Vec::new(),
            pool: Default::default(),
            pool_max: 0,
            pool_min: 1024,
            pool_first: false,
            pooled: kvpool > 0,
            bg: false,
            copies: Vec::new(),
            out: None,
            quarantined: Vec::new(),
            quarantined_back: Vec::new(),
        }
    });
    if let Some(HostParkSettings { mib, floor, idle, ttl, ahead }) = host_park_cfg
        && let Some(p) = park.as_mut()
    {
        // Chunks are taken only from free memory (MemFree above the floor): the embedding and PLE tables (about 20 GiB) are read
        // through the page cache at every launch, and a chunk taken by evicting page cache evicts them too (v3.0.460). Under
        // real shortage (MemAvailable, which counts their cache, under the floor plus them) host-parked conversations go.
        let tables = usize::try_from(s.host_table_bytes()).unwrap_or(usize::MAX);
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
    if let Some(PrefixPoolSettings { max, min, first }) = prefix_pool_cfg
        && let Some(p) = park.as_mut()
    {
        p.pool_min = min;
        p.pool_max = max;
        p.pool_first = first;
        eprintln!("astral: shared prefix pool: up to {max} prefixes (a prompt's leading system turns, at least {min} tokens) on the host tier");
        if p.pool_first {
            eprintln!("astral: shared prefixes: the first of two ends close together is stored");
        }
    }
    let log_tokens = !astral_core::settings::var_os("ASTRAL_REQUEST_LOG_TOKENS").is_some_and(|v| v == "0");
    let log_rounds = flag("ASTRAL_REQUEST_LOG_ROUNDS");
    if log_rounds {
        eprintln!("astral: the request log records prompts and speculative rounds (ASTRAL_REQUEST_LOG_ROUNDS=1, lab only)");
    }
    if let Some((n, min)) = lookup {
        eprintln!("astral: prompt lookup in place of the draft's proposal (the last {n} tokens recurring, {min}..={} tokens after them)", block - 1);
    }
    if let Some(r) = draft_temp {
        if !s.proposes_shares() {
            return Err(AstralError::Invalid("ASTRAL_Q4_DRAFT_TEMP takes ASTRAL_Q4_LAZY_DRAFT".into()));
        }
        eprintln!("astral: a sampled request's drafts are drawn at {r} times its temperature");
    }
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
        gpu_sample: !astral_core::settings::var_os("ASTRAL_Q4_GPU_SAMPLE").is_some_and(|v| v == "0"),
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
        if st.names_completed > 0 {
            v["names_completed"] = json!(st.names_completed);
        }
        if b.turns.is_some() {
            v["merged_ms"] = json!(st.merged_ms);
            v["merged_part_ms"] = json!(st.merged_part_ms);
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
        v["io_read_scope"] = json!("process_window");
        v["first_ms_scope"] = json!("worker_start_to_first_send");
        trace.record("request_end", v);
    }
}

/// One launch of `a`'s prefill or one round of its decode, on the session's state (its own); Some(finish) when it is over. Before a
/// prefill launch `gate` is asked with the prompt tokens left: true ends the request there ("cancelled").
fn advance(b: &mut Backend, a: &mut Active, gate: &dyn Fn(&Job, usize) -> bool) -> Result<Option<&'static str>> {
    let result = advance_inner(b, a, gate);
    account_reads(&mut a.st, result)
}

// Drain before propagating an error, including a failed forced closing prefill after a merged verify.
fn account_reads<T>(st: &mut Stats, result: Result<T>) -> Result<T> {
    add_host_rows(&mut st.host_rows, astral_model::qwen4::session::take_host_rows());
    result
}

fn add_host_rows(total: &mut (u64, f64, f64), read: (u64, f64, f64)) {
    total.0 += read.0;
    total.1 += read.1;
    total.2 = total.2.max(read.2);
}

fn advance_inner(b: &mut Backend, a: &mut Active, gate: &dyn Fn(&Job, usize) -> bool) -> Result<Option<&'static str>> {
    let k = Knobs { block: b.block as u64, gpu_sample: b.gpu_sample, spec_sample: b.spec_sample, spec_lead: b.spec_lead, draft_temp: b.draft_temp, lookup: b.lookup };
    let (job, st) = (&a.job, &mut a.st);
    let fin = match &mut a.ph {
        Phase::Prefill(p) => {
            p.look_ahead(&b.s, job, k);
            match p.launch(&mut b.s, &mut b.pc, &mut b.park, job, st, gate)? {
                Launched::More => return Ok(None),
                Launched::Stopped => return Ok(Some("cancelled")),
                Launched::Done => {
                    let d = Decode::start(&mut b.s, &mut b.pc, &mut b.sample_scratch, job, st, k, p)?;
                    let r = (d.fin, d.td);
                    a.ph = Phase::Decode(d);
                    r
                }
            }
        }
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
            b.remember(prefix_marks(&held, job.salt));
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
                    "host_rows": st.host_rows, "held": held, "prompt_tokens": job.prompt.len(), "yields": job.yields + 1, "class": job.class.name(),
                    "ms": st.t_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3), "park": st.park, "park_ms": st.park_ms, "reuse": st.reuse, "reused_tokens": st.reused,
                }),
            );
        }
        rx.requeue(job);
        return;
    }
    finish(b, &mut a, result);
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
            } else if f == "stop" || f == "budget" || f == "name" {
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
/// it is the model's last token the thinking budget allows (sent; the request goes on through [`force_close`]). Some("name") when it
/// ends a tool name early that only one of the request's tools starts with (not sent; the request goes on through [`force_name`]).
fn emit(job: &Job, st: &mut Stats, t: u32) -> Option<&'static str> {
    if job.stop_ids.contains(&t) || job.halt.load(Ordering::Relaxed) {
        return Some("stop");
    }
    if let Some(n) = &job.names {
        use crate::engine::NameStep;
        st.name_at = match st.name_at {
            None => (t == n.tool_open).then_some(0),
            Some(i) => match n.step(&st.tokens[st.tokens.len() - i..], t) {
                NameStep::On => Some(i + 1),
                NameStep::Over => None,
                NameStep::Rest(r) => {
                    st.name_rest = r.to_vec();
                    return Some("name");
                }
            },
        };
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
        (Some(_), Some(b)) if crate::qwen4chat::ends_reasoning(t, b.close, b.tool_open) => {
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
    let mut seq = Vec::with_capacity(b.end.len() + 1);
    seq.push(t);
    seq.extend_from_slice(&b.end);
    send_text(s, job, st, &seq, 1, sp, gpu, scratch)
}

/// The model ended a tool name early: sends the rest of the name ([`Stats::name_rest`]) and computes it, then sends the
/// next token, as [`force_close`] does for the closing text.
fn force_name(s: &mut Session, job: &Job, st: &mut Stats, sp: Option<&Sampling>, gpu: bool, scratch: &mut SampleScratch) -> Result<(u32, Option<&'static str>)> {
    let rest = std::mem::take(&mut st.name_rest);
    st.names_completed += 1;
    send_text(s, job, st, &rest, 0, sp, gpu, scratch)
}

/// Goes on after a round that a spent thinking budget or a tool name ended at `t`; any other finish stays.
fn go_on(s: &mut Session, job: &Job, st: &mut Stats, (t, fin): (u32, Option<&'static str>), sp: Option<&Sampling>, gpu: bool, scratch: &mut SampleScratch) -> Result<(u32, Option<&'static str>)> {
    match fin {
        Some("budget") => force_close(s, job, st, t, sp, gpu, scratch),
        Some("name") => force_name(s, job, st, sp, gpu, scratch),
        _ => Ok((t, fin)),
    }
}

/// Computes `seq` (its first `sent` tokens are sent already, the others now) in one prefill and sends the token after it.
#[allow(clippy::too_many_arguments)]
fn send_text(s: &mut Session, job: &Job, st: &mut Stats, seq: &[u32], sent: usize, sp: Option<&Sampling>, gpu: bool, scratch: &mut SampleScratch) -> Result<(u32, Option<&'static str>)> {
    let t = seq[0];
    if s.committed() + seq.len() as u64 > u64::from(s.capacity) {
        return Ok((t, Some("length")));
    }
    for &x in &seq[sent..] {
        if let Some(f) = emit(job, st, x) {
            return Ok((x, Some(f)));
        }
    }
    let stop = |_: usize| job.cancel.load(Ordering::Relaxed);
    let next = match sp {
        None => match s.prefill_greedy_until_marked(seq, &[], stop, |_: &mut Session, _: usize| Ok(()))? {
            Some(x) => x,
            None => return Ok((t, Some("cancelled"))),
        },
        Some(sp) => {
            if !s.prefill_launch_until(seq, stop)? {
                return Ok((t, Some("cancelled")));
            }
            draw_row0(s, st, sp, gpu, scratch)?
        }
    };
    let fin = emit(job, st, next);
    Ok((next, fin))
}

fn row_map_enabled(val: Option<&std::ffi::OsStr>) -> bool {
    val != Some(std::ffi::OsStr::new("0"))
}

#[cfg(test)]
mod draw_tests;
#[cfg(test)]
pub(crate) mod tests;

#[test]
fn row_map_enabled_defaults_on_with_zero_opt_out() {
    use std::ffi::OsStr;
    assert!(row_map_enabled(None));
    assert!(row_map_enabled(Some(OsStr::new("1"))));
    assert!(!row_map_enabled(Some(OsStr::new("0"))));
}

#[test]
fn interleaved_reads_stay_with_the_request_that_launched_them() {
    let mut a = (0, 0.0, 0.0);
    let mut b = (0, 0.0, 0.0);
    add_host_rows(&mut a, (1, 2.0, 2.0));
    add_host_rows(&mut b, (1, 5.0, 5.0));
    add_host_rows(&mut a, (1, 3.0, 3.0));
    assert_eq!(b, (1, 5.0, 5.0));
    assert_eq!(a, (2, 5.0, 3.0));
}

#[test]
fn validate_config_rejects_invalid_draft_config_without_gpu() {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("astral-q4-draft-test-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    let base_cfg = || Qwen4Config { dir: dir.join("missing-model"), draft: Some(dir.clone()), ctx: 4096, tmax: 128, queue: 8, looped: None };
    let empty_env = |_: &str| None;

    // Missing config.json.
    assert!(validate_config_with(&base_cfg(), empty_env).is_err());

    // Malformed JSON.
    std::fs::write(dir.join("config.json"), b"{not json").unwrap();
    let err = validate_config_with(&base_cfg(), empty_env).unwrap_err().to_string();
    assert!(err.contains("draft config"), "{err}");

    // Valid JSON missing DraftSpec fields.
    std::fs::write(dir.join("config.json"), b"{}").unwrap();
    let err = validate_config_with(&base_cfg(), empty_env).unwrap_err().to_string();
    assert!(err.contains("dflash_config"), "{err}");

    // Valid DraftSpec JSON passes without touching GPU.
    let valid_draft = json!({
        "architectures": ["DFlash2DraftModel"],
        "use_gemma_norm": false,
        "is_causal": true,
        "use_sliding_window": true,
        "attention_bias": false,
        "hidden_act": "silu",
        "has_embed_tokens": false,
        "tie_word_embeddings": false,
        "partial_rotary_factor": 1.0,
        "is_neox_style": true,
        "rope_parameters": { "rope_type": "default" },
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": 32,
        "block_size": 8,
        "vocab_size": 1024,
        "draft_vocab_size": 1024,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "dflash_config": {
            "attention_mode": "gqa",
            "output_multiplier": 1.0,
            "final_logit_softcapping": null,
            "projector_type": null,
            "attention_sink_bias": false,
            "attention_value_scale": null,
            "target_layer_ids": [0, 1],
            "block_size": 8,
            "mask_token_id": 0,
            "conv_kernel_size": 4,
            "conv_group_size": 8,
            "selector_rank": 4,
            "selector_top_k": 16
        }
    });
    std::fs::write(dir.join("config.json"), valid_draft.to_string()).unwrap();
    let settings = validate_config_with(&base_cfg(), empty_env).unwrap();
    assert_eq!(settings.block, 8);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn validate_config_rejects_invalid_qwen4_flag_combinations_without_gpu() {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("astral-q4-flags-test-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    let valid_draft = json!({
        "architectures": ["DFlash2DraftModel"],
        "use_gemma_norm": false,
        "is_causal": true,
        "use_sliding_window": true,
        "attention_bias": false,
        "hidden_act": "silu",
        "has_embed_tokens": false,
        "tie_word_embeddings": false,
        "partial_rotary_factor": 1.0,
        "is_neox_style": true,
        "rope_parameters": { "rope_type": "default" },
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": 32,
        "block_size": 8,
        "vocab_size": 1024,
        "draft_vocab_size": 1024,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "dflash_config": {
            "attention_mode": "gqa",
            "output_multiplier": 1.0,
            "final_logit_softcapping": null,
            "projector_type": null,
            "attention_sink_bias": false,
            "attention_value_scale": null,
            "target_layer_ids": [0, 1],
            "block_size": 8,
            "mask_token_id": 0,
            "conv_kernel_size": 4,
            "conv_group_size": 8,
            "selector_rank": 4,
            "selector_top_k": 16
        }
    });
    std::fs::write(dir.join("config.json"), valid_draft.to_string()).unwrap();

    let env_from = |pairs: &[(&str, &str)]| {
        let map: std::collections::HashMap<String, std::ffi::OsString> = pairs.iter().map(|(k, v)| ((*k).to_string(), std::ffi::OsString::from(v))).collect();
        move |k: &str| map.get(k).cloned()
    };
    let trunk_no_draft = Qwen4Config { dir: dir.join("missing-model"), draft: None, ctx: 4096, tmax: 128, queue: 8, looped: None };
    let trunk_with_draft = Qwen4Config { draft: Some(dir.clone()), ..trunk_no_draft.clone() };
    let looped_no_draft = Qwen4Config { looped: Some((dir.join("loop"), Some(2))), ..trunk_no_draft.clone() };
    let looped_with_draft = Qwen4Config { draft: Some(dir.clone()), ..looped_no_draft.clone() };

    let expect_err = |cfg: &Qwen4Config, pairs: &[(&str, &str)], needle: &str| {
        let err = validate_config_with(cfg, env_from(pairs)).unwrap_err().to_string();
        assert!(err.contains(needle), "expected {needle:?} in {err:?} for {pairs:?}");
    };

    // Looped-attention conflicts.
    expect_err(&looped_with_draft, &[], "looped plan");
    expect_err(&looped_no_draft, &[("ASTRAL_Q4_REUSE", "1")], "looped plan");

    // KV pool invariants.
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_KVPOOL", "1024")], "ASTRAL_Q4_KVPOOL");
    expect_err(
        &trunk_no_draft,
        &[("ASTRAL_Q4_KVPOOL", "1024"), ("ASTRAL_Q4_REUSE", "1"), ("ASTRAL_Q4_PARK", "512"), ("ASTRAL_Q4_HOST_PARK", "1024"), ("ASTRAL_Q4_HOST_PARK_AHEAD", "1")],
        "ASTRAL_Q4_KVPOOL",
    );
    expect_err(
        &trunk_no_draft,
        &[("ASTRAL_Q4_KVPOOL", "1024"), ("ASTRAL_Q4_REUSE", "1"), ("ASTRAL_Q4_PARK", "512"), ("ASTRAL_Q4_HOST_PARK", "1024"), ("ASTRAL_Q4_KVPOOL_STATES", "4"), ("ASTRAL_Q4_KVPOOL_WARM", "4")],
        "ASTRAL_Q4_KVPOOL",
    );

    // Sessions invariants.
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_SESSIONS", "2")], "ASTRAL_Q4_SESSIONS");
    expect_err(
        &trunk_no_draft,
        &[
            ("ASTRAL_Q4_REUSE", "1"),
            ("ASTRAL_Q4_PARK", "512"),
            ("ASTRAL_Q4_HOST_PARK", "1024"),
            ("ASTRAL_Q4_KVPOOL", "1024"),
            ("ASTRAL_Q4_KVPOOL_STATES", "3"),
            ("ASTRAL_Q4_KVPOOL_WARM", "1"),
            ("ASTRAL_Q4_SESSIONS", "2"),
        ],
        "ASTRAL_Q4_SESSIONS",
    );
    expect_err(
        &trunk_no_draft,
        &[("ASTRAL_Q4_REUSE", "1"), ("ASTRAL_Q4_PARK", "512"), ("ASTRAL_Q4_HOST_PARK", "1024"), ("ASTRAL_Q4_KVPOOL", "1024"), ("ASTRAL_Q4_SESSIONS", "2"), ("ASTRAL_Q4_SESSIONS_SHARE", "95")],
        "ASTRAL_Q4_SESSIONS",
    );

    // Merge invariants.
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_MERGE", "4")], "ASTRAL_Q4_MERGE");
    expect_err(
        &trunk_no_draft,
        &[("ASTRAL_Q4_REUSE", "1"), ("ASTRAL_Q4_PARK", "512"), ("ASTRAL_Q4_HOST_PARK", "1024"), ("ASTRAL_Q4_KVPOOL", "1024"), ("ASTRAL_Q4_SESSIONS", "2"), ("ASTRAL_Q4_MERGE", "4")],
        "ASTRAL_Q4_MERGE",
    );

    // Reuse checkpoint invariants.
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_REUSE_CK", "100")], "ASTRAL_Q4_REUSE_CK");
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_REUSE_TAIL", "2")], "ASTRAL_Q4_REUSE_TAIL");
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_REUSE_END", "64")], "ASTRAL_Q4_REUSE_END");
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_REUSE_END_IN_MIN", "abc")], "ASTRAL_Q4_REUSE_END_IN_MIN");

    // Spec sample lead, park, host park, and prefix pool invariants.
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_SPEC_SAMPLE_LEAD", "65")], "ASTRAL_Q4_SPEC_SAMPLE_LEAD");
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_PARK", "512")], "ASTRAL_Q4_PARK takes ASTRAL_Q4_REUSE=1");
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_REUSE", "1"), ("ASTRAL_Q4_PARK", "512"), ("ASTRAL_Q4_PARK_MIN", "0")], "ASTRAL_Q4_PARK_MIN");
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_HOST_PARK", "1024")], "ASTRAL_Q4_HOST_PARK takes ASTRAL_Q4_PARK");
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_PREFIX_POOL", "4")], "ASTRAL_Q4_PREFIX_POOL takes ASTRAL_Q4_HOST_PARK");
    expect_err(
        &trunk_no_draft,
        &[("ASTRAL_Q4_REUSE", "1"), ("ASTRAL_Q4_PARK", "512"), ("ASTRAL_Q4_HOST_PARK", "1024"), ("ASTRAL_Q4_PREFIX_POOL", "4"), ("ASTRAL_Q4_PREFIX_MIN", "0")],
        "ASTRAL_Q4_PREFIX_MIN",
    );

    // Lookup and draft temp invariants.
    expect_err(&trunk_no_draft, &[("ASTRAL_Q4_LOOKUP", "4")], "ASTRAL_Q4_LOOKUP takes a draft");
    expect_err(&trunk_with_draft, &[("ASTRAL_Q4_LOOKUP", "1")], "ASTRAL_Q4_LOOKUP=1");
    expect_err(&trunk_with_draft, &[("ASTRAL_Q4_LOOKUP", "4"), ("ASTRAL_Q4_LOOKUP_MIN", "8")], "ASTRAL_Q4_LOOKUP_MIN");
    expect_err(&trunk_with_draft, &[("ASTRAL_Q4_DRAFT_TEMP", "0.01")], "ASTRAL_Q4_DRAFT_TEMP=0.01");
    expect_err(&trunk_with_draft, &[("ASTRAL_Q4_DRAFT_TEMP", "0.7")], "ASTRAL_Q4_DRAFT_TEMP takes ASTRAL_Q4_LAZY_DRAFT");

    // Valid full-featured combination passes without GPU.
    let valid = validate_config_with(
        &trunk_with_draft,
        env_from(&[
            ("ASTRAL_Q4_REUSE", "1"),
            ("ASTRAL_Q4_REUSE_CK", "256"),
            ("ASTRAL_Q4_REUSE_TAIL", "2"),
            ("ASTRAL_Q4_REUSE_END", "64"),
            ("ASTRAL_Q4_REUSE_END_IN", "1"),
            ("ASTRAL_Q4_REUSE_END_IN_MIN", "512"),
            ("ASTRAL_Q4_PARK", "1024"),
            ("ASTRAL_Q4_PARK_MIN", "4096"),
            ("ASTRAL_Q4_HOST_PARK", "4096"),
            ("ASTRAL_Q4_KVPOOL", "2048"),
            ("ASTRAL_Q4_KVPOOL_STATES", "6"),
            ("ASTRAL_Q4_KVPOOL_WARM", "3"),
            ("ASTRAL_Q4_SESSIONS", "2"),
            ("ASTRAL_Q4_SESSIONS_SHARE", "70"),
            ("ASTRAL_Q4_LAZY", "1"),
            ("ASTRAL_Q4_LAZY_DRAFT", "1"),
            ("ASTRAL_Q4_MERGE", "4"),
            ("ASTRAL_Q4_MERGE_SIDE", "2"),
            ("ASTRAL_Q4_PREFIX_POOL", "4"),
            ("ASTRAL_Q4_PREFIX_MIN", "2048"),
            ("ASTRAL_Q4_LOOKUP", "4"),
            ("ASTRAL_Q4_LOOKUP_MIN", "2"),
            ("ASTRAL_Q4_SPEC_SAMPLE_LEAD", "8"),
            ("ASTRAL_Q4_DRAFT_TEMP", "0.7"),
        ]),
    )
    .unwrap();
    assert_eq!(valid.block, 8);
    assert_eq!(valid.sessions, 2);
    assert_eq!(valid.merge, 4);
    assert_eq!(valid.lookup, Some((4, 2)));
    assert_eq!(valid.draft_temp, Some(0.7));
    assert_eq!(valid.spec_lead, 8);
    let _ = std::fs::remove_dir_all(&dir);
}
