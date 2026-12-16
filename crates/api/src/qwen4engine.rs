// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Q4-15: the engine thread for Qwen4. One session, with an optional DFlash2 draft, runs one request at a time:
//! a greedy request in speculative rounds (anchor and drafts verified in one launch, then committed) or in plain
//! steps, a sampled one in plain steps drawn on the host (Q4-21: from candidates found on the GPU with ASTRAL_Q4_GPU_SAMPLE=1,
//! in speculative rounds with ASTRAL_Q4_SPEC_SAMPLE=1). The prefill asks for a cancel before every launch, and a
//! request ends at its first stop token: nothing runs after it.

use crate::engine::{Engine, Event, Job};
use astral_core::{AstralError, Result};
use astral_model::qwen4::draft_ref::DraftSpec;
use astral_model::qwen4::session::{Chain, Parked, PrefixCache, Session, Weights, END_MARKS};
use serde_json::json;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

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
    /// Q4-21 (`ASTRAL_Q4_GPU_SAMPLE=1`): a sampled row's candidates found on the GPU (the same draws as on the host).
    gpu_sample: bool,
    /// Q4-21 (`ASTRAL_Q4_SPEC_SAMPLE=1`): sampled requests in speculative rounds (the draft's tokens accepted with the target's
    /// probability, a rejected one replaced from the rest: the target's distribution).
    spec_sample: bool,
    /// Q4-21 (`ASTRAL_Q4_SPEC_SAMPLE_LEAD=<n>`, default 4): plain steps before the speculative rounds of a sampled request, so that its
    /// first visible text (after the opening tokens a client does not show) is not held for a round (HX16).
    spec_lead: usize,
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
}

/// Q4-23: conversations parked on the device ([`Session::park`]), so that a request of one of them (the main session's after a
/// subagent's, or a subagent's after another's) continues it instead of a cold prefill.
struct Park {
    lanes: Vec<Lane>,
    /// Device bytes the parked states may take (`ASTRAL_Q4_PARK`, MiB).
    budget: usize,
    /// A conversation is parked when a request would leave at least this many of its tokens (`ASTRAL_Q4_PARK_MIN`, default 8192).
    min: usize,
    clock: u64,
}

struct Lane {
    chain: Chain,
    state: Parked,
    used: u64,
}

impl Lane {
    fn bytes(&self) -> usize {
        self.state.bytes() + self.chain.bytes()
    }
}

/// A parked conversation unused for this many requests goes first when room is needed.
const PARK_STALE: u64 = 64;

/// Device bytes left free beside a new parked state (the next prompt-end checkpoint and other small allocations).
const PARK_SLACK: usize = 256 << 20;

impl Park {
    fn bytes(&self) -> usize {
        self.lanes.iter().map(Lane::bytes).sum()
    }

    /// Drops parked states until `need` more bytes fit: stale ones first, then the shortest (cheapest to prefill again).
    fn make_room(&mut self, need: usize) -> usize {
        let mut gone = 0;
        while self.bytes() + need > self.budget && self.drop_one() {
            gone += 1;
        }
        gone
    }

    /// Drops the parked state [`Park::make_room`] would drop first; false when there is none.
    fn drop_one(&mut self) -> bool {
        let clock = self.clock;
        let Some(i) = (0..self.lanes.len()).min_by_key(|&i| (clock.saturating_sub(self.lanes[i].used) <= PARK_STALE, self.lanes[i].chain.held())) else {
            return false;
        };
        self.lanes.remove(i);
        true
    }
}

/// Q4-23: before `prompt`'s prefix lookup. Unparks the parked conversation that `prompt` continues (when it skips more than the
/// session's own state would), and first parks the session's conversation when the request would leave at least `min` of its
/// tokens. Returns what it did ("" for nothing).
fn switch(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, prompt: &[u32]) -> Result<&'static str> {
    park.clock += 1;
    let here = pc.hit(prompt);
    let best = park.lanes.iter().enumerate().map(|(i, l)| (l.chain.hit_of(prompt), i)).filter(|&(h, _)| h > here).max();
    let held = pc.parkable(s);
    let lose = held.map_or(0, |n| n.saturating_sub(here));
    let keep = held.is_some() && lose >= park.min && (best.is_some() || here < park.min);
    if best.is_none() && !keep {
        return Ok("");
    }
    let target = best.map(|(_, i)| park.lanes.remove(i));
    let mut did = "";
    if keep && let Some(n) = held {
        // The budget counts the lanes without the target (its buffers go once it is unparked below), but until then they are still
        // on the device: the copy must also fit in what the device has free now, with PARK_SLACK to spare. Lanes are dropped only
        // when that lets it fit (the budget first, then the free memory).
        let need = s.park_bytes(n);
        if need <= park.budget && s.device_free()? + park.bytes() >= need + PARK_SLACK {
            park.make_room(need);
            while s.device_free()? < need + PARK_SLACK && park.drop_one() {}
        }
        if park.bytes() + need <= park.budget && s.device_free()? >= need + PARK_SLACK {
            match s.park() {
                Ok(state) => {
                    let chain = pc.take_chain()?;
                    park.lanes.push(Lane { chain, state, used: park.clock });
                    did = "parked";
                }
                Err(e) => eprintln!("astral: park of {n} tokens failed ({e}); the conversation is dropped"),
            }
        }
    }
    if let Some(mut l) = target {
        // The session's own conversation (if not parked) is overwritten from here.
        drop(pc.take_chain()?);
        if let Err(e) = s.unpark(&l.state, l.chain.checkpoint_mut()) {
            s.reset()?;
            eprintln!("astral: unpark failed ({e}); cold start");
            return Ok("unpark-failed");
        }
        pc.put_chain(l.chain)?;
        did = if did.is_empty() { "unparked" } else { "switched" };
    }
    Ok(did)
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
            while let Ok(job) = rx.recv() {
                if let Err(e) = run_job(&mut b, &job) {
                    let _ = job.tx.send(Event::Error(e.to_string()));
                }
            }
        },
    )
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
    if let Some(d) = &cfg.draft {
        let bytes = s.attach_draft(d)?;
        eprintln!("astral: DFlash2 draft attached ({} MiB, block {block})", bytes >> 20);
    }
    // Q4-20: every graph shape captured before the first request (none without ASTRAL_Q4_GRAPH).
    let graphs = s.warm_graphs()?;
    if graphs > 0 {
        eprintln!("astral: {graphs} CUDA graphs captured");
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
        .then(|| PrefixCache::with_marks(every, cfg.tmax).with_tails(tails).with_end(end).with_end_inner(flag_in).with_end_inner_min(in_min));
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
            (mib > 0).then(|| Park { lanes: Vec::new(), budget: mib << 20, min, clock: 0 })
        }
    };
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
    Ok(Backend { s, block, pc, gpu_sample: flag("ASTRAL_Q4_GPU_SAMPLE"), spec_sample: flag("ASTRAL_Q4_SPEC_SAMPLE"), spec_lead, park, log_tokens, log_rounds, lookup })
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
    lanes: (usize, usize),
    /// v3.0.453 (ASTRAL_REQUEST_LOG_ROUNDS): the request's speculative rounds; None when the log does not record them.
    round_log: Option<Vec<RoundRec>>,
    /// v3.0.455 (ASTRAL_Q4_LOOKUP): the rounds whose drafts came from the prompt lookup, and how many of those the target accepted.
    lookups: usize,
    lookup_accepted: usize,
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
}

/// The request log's `round_log`: one `[c0, drafts, accepted, kept, propose_us, verify_us, lookup (0/1)]` array per round.
fn round_log_json(log: &[RoundRec]) -> serde_json::Value {
    json!(log.iter().map(|r| json!([r.c0, r.drafts, r.acc, r.kept, r.propose_us, r.verify_us, u8::from(r.lookup)])).collect::<Vec<_>>())
}

/// Counts a round's lookup drafts and, when the lab request log records rounds, times the round (no clock read otherwise).
#[allow(clippy::too_many_arguments)]
fn log_round(st: &mut Stats, c0: u64, drafts: Vec<u32>, acc: usize, kept: usize, lookup: bool, tp: Option<Instant>, tv: Option<Instant>) {
    if lookup {
        st.lookups += 1;
        st.lookup_accepted += acc;
    }
    if let (Some(rl), Some(tp), Some(tv)) = (st.round_log.as_mut(), tp, tv) {
        let us = |d: std::time::Duration| u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
        rl.push(RoundRec { c0, drafts, acc, kept, propose_us: us(tv - tp), verify_us: us(tv.elapsed()), lookup });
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

fn run_job(b: &mut Backend, job: &Job) -> Result<()> {
    let (log_tokens, log_rounds, lookup_on) = (b.log_tokens, b.log_rounds, b.lookup.is_some());
    let end = |finish: &str, st: &Stats, committed: u64| {
        if let Some(trace) = &job.trace {
            let mut v = json!({
                "phase": "worker", "finish": finish, "committed_end": committed, "worker_enqueued_tokens": st.emitted,
                "mode": st.mode, "prompt_tokens": job.prompt.len(), "prefill_ms": st.prefill_ms, "decode_ms": st.decode_ms,
                "rounds": st.rounds, "accepted": st.accepted, "tokens": if log_tokens { json!(st.tokens) } else { serde_json::Value::Null }, "reuse": st.reuse, "reused_tokens": st.reused, "marks": st.marks, "sample_full_rows": st.sample_full_rows,
                "begin_ms": st.begin_ms, "first_ms": st.first_ms, "park": st.park, "park_ms": st.park_ms, "parked": st.lanes,
            });
            if lookup_on {
                v["lookup_rounds"] = json!(st.lookups);
                v["lookup_accepted"] = json!(st.lookup_accepted);
            }
            if log_rounds {
                v["prompt"] = json!(job.prompt);
                v["max_tokens"] = json!(job.max_tokens);
                v["round_log"] = st.round_log.as_deref().map_or(serde_json::Value::Null, round_log_json);
            }
            trace.record("request_end", v);
        }
    };
    if job.prompt.is_empty() || job.max_tokens == 0 {
        end("length", &Stats::default(), 0);
        let _ = job.tx.send(Event::Done { finish: "length", cached: 0 });
        return Ok(());
    }
    if job.cancelled_in_queue() {
        return Ok(());
    }
    let mut st = Stats { t_start: Some(Instant::now()), round_log: b.log_rounds.then(Vec::new), ..Stats::default() };
    let mut reset = false;
    let result = (|| {
        let start = match b.pc.as_mut() {
            Some(pc) => {
                if let Some(park) = b.park.as_mut() {
                    let t = Instant::now();
                    st.park = switch(&mut b.s, pc, park, &job.prompt)?;
                    st.park_ms = t.elapsed().as_secs_f64() * 1e3;
                    st.lanes = (park.lanes.len(), park.bytes());
                }
                let (n, how) = pc.begin(&mut b.s, &job.prompt)?;
                (st.reuse, st.reused) = (how, n);
                st.begin_ms = st.t_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                n
            }
            None => {
                b.s.reset()?;
                0
            }
        };
        reset = true;
        run_tokens(b, job, &mut st, start)
    })();
    if let Some(pc) = b.pc.as_mut() {
        match &result {
            Ok(f) if *f != "cancelled" => pc.finished(&b.s, &job.prompt, &st.tokens),
            _ => pc.forget(),
        }
        st.marks = pc.marks();
    }
    end(result.as_ref().ok().copied().unwrap_or("error"), &st, if reset { b.s.committed() } else { 0 });
    let finish = result?;
    if finish != "cancelled" {
        let _ = job.tx.send(Event::Done { finish, cached: st.reused });
    }
    Ok(())
}

/// Q4-21: sends a speculative round's accepted drafts and then `next` until the request ends; returns how many drafts the
/// session keeps (commits). A draft that is a stop token ends the request unsent: it and the drafts after it are not kept, so the
/// state holds the prompt and exactly the tokens sent, and the next request of the conversation continues from it (HX17: a stop
/// among the accepted drafts left the state past the history, and the next request rewound and prefilled the answer again).
fn emit_round(job: &Job, st: &mut Stats, accepted: &[u32], next: u32, fin: &mut Option<&'static str>) -> usize {
    for (j, &x) in accepted.iter().chain(std::iter::once(&next)).enumerate() {
        *fin = emit(job, st, x);
        if let Some(f) = *fin {
            return if j >= accepted.len() {
                accepted.len()
            } else if f == "stop" {
                j
            } else {
                j + 1
            };
        }
    }
    accepted.len()
}

/// Sends one token; Some(finish) when the request is over (a stop token, a cancel or the length).
fn emit(job: &Job, st: &mut Stats, t: u32) -> Option<&'static str> {
    if job.stop_ids.contains(&t) {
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
    (st.emitted >= job.max_tokens).then_some("length")
}

fn run_tokens(b: &mut Backend, job: &Job, st: &mut Stats, start: usize) -> Result<&'static str> {
    let Backend { s, block, pc, gpu_sample, spec_sample, spec_lead, lookup, .. } = b;
    let (gpu_sample, spec_sample, spec_lead, lookup) = (*gpu_sample, *spec_sample, *spec_lead, *lookup);
    let block = *block as u64;
    let stop = || job.cancel.load(Ordering::Relaxed);
    let t0 = Instant::now();
    // Q4-21 (ASTRAL_Q4_REUSE_CK): a host checkpoint at each mark point, taken between the prefill's launches.
    // Q4-21 (ASTRAL_Q4_REUSE_END): and at the prefill's end point when it is not a grid point.
    let grid: Vec<usize> = pc.as_ref().map(|pc| pc.mark_points(start, job.prompt.len())).unwrap_or_default();
    let endp = pc.as_ref().and_then(|pc| pc.end_point(start, job.prompt.len())).filter(|p| !grid.contains(p));
    let mut marks: Vec<usize> = grid.iter().copied().chain(endp).map(|m| m - start).collect();
    marks.sort_unstable();
    let mut on_mark = |s: &mut Session, o: usize| match pc.as_mut() {
        Some(pc) => pc.mark(s, &job.prompt[..start + o], endp == Some(start + o)),
        None => Ok(()),
    };
    // Q4-18: the state already holds the prompt's first `start` tokens.
    let rest = &job.prompt[start..];
    let cap = u64::from(s.capacity);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    if let Some((temp, top_p, seed)) = job.sampling {
        let sp = Sampling { temp, top_p, top_k: job.top_k, seed };
        let span = sp.span();
        st.mode = "plain-sampled";
        let Some(l) = s.prefill_until_marked(rest, &marks, stop, &mut on_mark)? else { return Ok("cancelled") };
        if let Some(pc) = pc.as_mut() {
            pc.prefilled(s, &job.prompt)?;
        }
        st.prefill_ms = ms(t0);
        let td = Instant::now();
        let (w, mass) = sp.dist(host_cands(&l, span));
        let mut t = pick(&w, unit(seed, s.committed()) * mass);
        let mut fin = emit(job, st, t);
        if spec_sample && job.use_draft && s.draft().is_some() {
            st.mode = "spec-sampled";
            for _ in 0..spec_lead {
                if fin.is_some() {
                    break;
                }
                if s.committed() >= cap {
                    fin = Some("length");
                    break;
                }
                t = sampled_step(s, st, &sp, gpu_sample, t)?;
                fin = emit(job, st, t);
            }
            let mut lk = lookup.map(|(n, min)| Lookup::new(n, min, (block - 1) as usize, &job.prompt, (job.prompt.len() + job.max_tokens).min(cap as usize)));
            while fin.is_none() {
                if s.committed() + block > cap {
                    fin = Some("length");
                    break;
                }
                let tp = st.round_log.is_some().then(Instant::now);
                let hit = lk.as_mut().and_then(|l| l.propose(&st.tokens));
                let looked = hit.is_some();
                let drafts = match hit {
                    Some(d) => d,
                    None => s.propose(t, None)?,
                };
                let tv = tp.map(|_| Instant::now());
                let mut step = Vec::with_capacity(drafts.len() + 1);
                step.push(t);
                step.extend_from_slice(&drafts);
                let c0 = s.committed();
                let rows = s.verify_rows(&step)?;
                let found = if gpu_sample { Some(s.cand_rows(rows, span, sp.top_k as usize)?) } else { None };
                let mut acc = 0;
                let mut next = 0;
                for i in 0..rows {
                    let row = match &found {
                        Some(f) => match &f[i] {
                            (m, Some(c)) => (*m, c.clone()),
                            (_, None) => {
                                st.sample_full_rows += 1;
                                host_cands(&s.logits_row(i)?, span)
                            }
                        },
                        None => host_cands(&s.logits_row(i)?, span),
                    };
                    let (w, mass) = sp.dist(row);
                    let pos = c0 + i as u64 + 1;
                    match drafts.get(i) {
                        Some(&d) => match judge(&w, mass, d, seed, pos) {
                            None => acc += 1,
                            Some(x) => {
                                next = x;
                                break;
                            }
                        },
                        None => next = pick(&w, unit(seed, pos) * mass),
                    }
                }
                t = next;
                let kept = emit_round(job, st, &drafts[..acc], t, &mut fin);
                s.commit(kept)?;
                st.rounds += 1;
                st.accepted += acc;
                log_round(st, c0, drafts, acc, kept, looked, tp, tv);
            }
            st.decode_ms = ms(td);
            return Ok(fin.unwrap_or("length"));
        }
        while fin.is_none() {
            if s.committed() >= cap {
                fin = Some("length");
                break;
            }
            t = sampled_step(s, st, &sp, gpu_sample, t)?;
            fin = emit(job, st, t);
        }
        st.decode_ms = ms(td);
        return Ok(fin.unwrap_or("length"));
    }
    let Some(mut t) = s.prefill_greedy_until_marked(rest, &marks, stop, &mut on_mark)? else { return Ok("cancelled") };
    if let Some(pc) = pc.as_mut() {
        pc.prefilled(s, &job.prompt)?;
    }
    st.prefill_ms = ms(t0);
    let td = Instant::now();
    let mut fin = emit(job, st, t);
    if job.use_draft && s.draft().is_some() {
        st.mode = "spec";
        let mut lk = lookup.map(|(n, min)| Lookup::new(n, min, (block - 1) as usize, &job.prompt, (job.prompt.len() + job.max_tokens).min(cap as usize)));
        while fin.is_none() {
            if s.committed() + block > cap {
                fin = Some("length");
                break;
            }
            let c0 = s.committed();
            let tp = st.round_log.is_some().then(Instant::now);
            let hit = lk.as_mut().and_then(|l| l.propose(&st.tokens));
            let looked = hit.is_some();
            let drafts = match hit {
                Some(d) => d,
                None => s.propose(t, None)?,
            };
            let tv = tp.map(|_| Instant::now());
            let mut step = Vec::with_capacity(drafts.len() + 1);
            step.push(t);
            step.extend_from_slice(&drafts);
            let choice = s.verify_greedy(&step)?;
            let acc = drafts.iter().zip(&choice).take_while(|(d, c)| d == c).count();
            t = choice[acc];
            let kept = emit_round(job, st, &drafts[..acc], t, &mut fin);
            s.commit(kept)?;
            st.rounds += 1;
            st.accepted += acc;
            log_round(st, c0, drafts, acc, kept, looked, tp, tv);
        }
    } else {
        st.mode = "plain";
        while fin.is_none() {
            if s.committed() >= cap {
                fin = Some("length");
                break;
            }
            t = s.step_greedy(t)?;
            fin = emit(job, st, t);
        }
    }
    st.decode_ms = ms(td);
    Ok(fin.unwrap_or("length"))
}

/// A uniform draw in [0, 1) from the seed and the position (SplitMix64).
fn unit(seed: u64, pos: u64) -> f64 {
    let mut z = (seed ^ pos.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// Q4-21: one plain step of a sampled request: consumes `t` and draws the next token (candidates on the GPU with `gpu`).
fn sampled_step(s: &mut Session, st: &mut Stats, sp: &Sampling, gpu: bool, t: u32) -> Result<u32> {
    let span = sp.span();
    let row = if gpu {
        s.step_launch(t)?;
        match s.cand_rows(1, span, sp.top_k as usize)?.pop() {
            Some((m, Some(c))) => (m, c),
            _ => {
                st.sample_full_rows += 1;
                host_cands(&s.logits_row(0)?, span)
            }
        }
    } else {
        host_cands(&s.step(t)?, span)
    };
    let (w, mass) = sp.dist(row);
    Ok(pick(&w, unit(sp.seed, s.committed()) * mass))
}

/// Q4-21: a draw never takes a token whose weight exp((logit - max) / temperature) is below exp(-SAMPLE_NATS), about 2e-9
/// of the most likely token's: the candidates are then a few hundred, found on the GPU (ASTRAL_Q4_GPU_SAMPLE) or the host alike.
const SAMPLE_NATS: f32 = 20.0;

/// Q4-21 (ASTRAL_Q4_SPEC_SAMPLE): the acceptance draw of a position uses another stream than its token draw.
const ACCEPT_SALT: u64 = 0x5DEE_CE66_D1A4_F00D;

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

    /// The distribution a row's candidates `(max, [(id, logit)])` give: by logit (ties by id), the first top_k, then the smallest
    /// prefix whose weight reaches top_p of theirs; (id, weight) and the weights' sum.
    fn dist(&self, (max, mut c): (f32, Vec<(u32, f32)>)) -> (Vec<(u32, f64)>, f64) {
        c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.top_k > 0 {
            c.truncate(self.top_k as usize);
        }
        let inv = 1.0 / f64::from(self.temp);
        let mut w: Vec<(u32, f64)> = c.into_iter().map(|(i, x)| (i, ((f64::from(x) - f64::from(max)) * inv).exp())).collect();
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
        let mass = w.iter().map(|p| p.1).sum();
        (w, mass)
    }
}

/// A row's candidates read on the host: its largest finite logit and every finite (index, logit) within `span` of it, the same
/// set as `astral_q4_sample_cand` (the bound computed in f32 as there).
fn host_cands(l: &[f32], span: f32) -> (f32, Vec<(u32, f32)>) {
    let m = l.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        return (m, Vec::new());
    }
    let lo = m - span;
    (m, l.iter().enumerate().filter(|(_, x)| x.is_finite() && **x >= lo).map(|(i, &x)| (i as u32, x)).collect())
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
    let rest: Vec<(u32, f64)> = w.iter().copied().filter(|p| p.0 != d).collect();
    if rest.is_empty() {
        return Some(d);
    }
    let rm: f64 = rest.iter().map(|p| p.1).sum();
    Some(pick(&rest, unit(seed, pos) * rm))
}

#[cfg(test)]
mod tests {
    use super::{emit_round, host_cands, judge, log_round, pick, round_log_json, unit, Lookup, Sampling, Stats};
    use crate::engine::{Event, Job};
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc};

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
    fn a_round_keeps_only_the_tokens_it_sent() {
        // Q4-21 (HX17): a stop among the accepted drafts ends the request unsent and is not kept (nor the drafts after it); a
        // length end keeps the token that reached it; a round that does not end keeps every accepted draft.
        let run = |max_tokens: usize, acc: &[u32], next: u32| {
            let (tx, rx) = mpsc::channel();
            let job = Job { prompt: vec![1], max_tokens, stop_ids: vec![99], use_draft: true, sampling: None, top_k: 0, cancel: Arc::new(AtomicBool::new(false)), tx, trace: None };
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
}
