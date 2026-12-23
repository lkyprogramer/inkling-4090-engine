// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Q4-15: the engine thread for Qwen4. One session, with an optional DFlash2 draft, runs one request at a time:
//! a greedy request in speculative rounds (anchor and drafts verified in one launch, then committed) or in plain
//! steps, a sampled one in plain steps drawn on the host (Q4-21: from candidates found on the GPU with ASTRAL_Q4_GPU_SAMPLE=1,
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
use astral_model::qwen4::session::{Chain, Checkpoint, Held, HostMove, HostParked, Parked, PrefillRun, PrefixCache, Session, Share, StateSlot, Weights, END_MARKS};
use serde_json::json;
use std::cell::Cell;
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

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

/// Q4-23: conversations parked on the device ([`Session::park`]), so that a request of one of them (the main session's after a
/// subagent's, or a subagent's after another's) continues it instead of a cold prefill. Q4-24 (`ASTRAL_Q4_HOST_PARK`): and below
/// them a host tier ([`HostTier`]): a conversation that needs to leave the device goes there instead of being dropped.
struct Park {
    lanes: Vec<Lane>,
    /// Device bytes the parked states may take (`ASTRAL_Q4_PARK`, MiB).
    budget: usize,
    /// A conversation is parked when a request would leave at least this many of its tokens (`ASTRAL_Q4_PARK_MIN`, default 8192).
    min: usize,
    clock: u64,
    /// Q4-24: the version the next parked state takes (each park makes a new one).
    ver: u64,
    host: Option<HostTier>,
    /// Q4-24: lanes the last switch moved to the host and dropped, for the request log.
    moves: (usize, usize),
    /// Q4-24: the last switch's milliseconds in demotions (host copies waited for or made, chunks taken at once) and in the
    /// restore from the host, for the request log.
    split_ms: (f64, f64),
    /// Q4-24: device-parked states let go of (unparked or dropped) while their host copies were still being written: their memory
    /// goes once those copies end ([`Park::reap`]), so that the request does not wait for them.
    retiring: Vec<(Parked, HostCopy)>,
    /// Q4-26 (`ASTRAL_Q4_PREFIX_POOL=<n>`, with the host tier; 0: off): shared prefixes (a prompt's leading system turns, which a
    /// client sends alike in each new conversation) on the host, at most `pool_max`, the least recently used going first.
    pool: Vec<Shared>,
    pool_max: usize,
    /// Q4-26 (`ASTRAL_Q4_PREFIX_MIN=<tokens>`, default 1024): the shortest prefix stored.
    pool_min: usize,
    /// KV-1 (`ASTRAL_Q4_KVPOOL`): device-parked conversations stay where they ran, in the session's block pool ([`Tier::Slot`]).
    pooled: bool,
    /// KV-1: whether the last request of the session's own conversation was a background one.
    bg: bool,
    /// KV-2: complete host copies of lanes still on the device, by version, so that such a lane leaves without a copy; and the one
    /// being written between the turns.
    copies: Vec<(u64, HostParked)>,
    out: Option<Leaving>,
}

/// KV-2: a state on its way to the host.
struct Leaving {
    what: Goes,
    h: HostParked,
    mv: HostMove,
}

/// KV-2: what leaves: a copy of the lane of this version, or the running request of this id.
#[derive(Clone, Copy, PartialEq)]
enum Goes {
    Lane(u64),
    Run(u64),
}

/// Q4-26: a shared prefix: its tokens and their [`prefix_marks`], its state on the host (no prompt-end checkpoint), when it was
/// last stored or used, and how often a request started from it.
struct Shared {
    tokens: Vec<u32>,
    marks: Vec<u64>,
    h: HostParked,
    at: Instant,
    hits: u64,
    /// KV-2: requests its state is on its way to: it stays until then.
    pins: usize,
}

/// Q4-26: of `prefixes`, the longest that `prompt` extends (shorter than it), as (tokens, index).
fn longest_prefix<'a>(prefixes: impl Iterator<Item = &'a [u32]>, prompt: &[u32]) -> Option<(usize, usize)> {
    prefixes.enumerate().filter(|(_, p)| !p.is_empty() && p.len() < prompt.len() && prompt.starts_with(p)).map(|(i, p)| (p.len(), i)).max()
}

/// Q4-26: the index of the oldest of `times`.
fn oldest(times: impl Iterator<Item = Instant>) -> Option<usize> {
    times.enumerate().min_by_key(|&(_, t)| t).map(|(i, _)| i)
}

/// Q4-24 (`ASTRAL_Q4_HOST_PARK=<MiB>`, with PARK): parked states in page-locked host memory, taken as needed.
struct HostTier {
    hs: HostStore,
    /// The stream host copies of device-parked states are written on, after a request ([`Park::write_behind`]).
    copy: Stream,
    /// KV-2: the stream states come back on while others run.
    back: Stream,
    ctx: Arc<Context>,
    /// An empty host chunk goes back after this long (`ASTRAL_Q4_HOST_PARK_IDLE`, s, default 600).
    idle: Duration,
    /// A host-parked conversation unused this long is dropped (`ASTRAL_Q4_HOST_PARK_TTL`, s, default 7200).
    ttl: Duration,
    /// Host-parked conversations are dropped while the host's available memory is under this many bytes: the floor plus the host
    /// tables ([`Session::host_table_bytes`]), whose page cache it counts.
    press: usize,
    /// `ASTRAL_Q4_HOST_PARK_AHEAD=1` (default off): every device-parked state is copied to the host after the request that parked
    /// it ([`Park::write_behind`]) with chunks for the whole device budget held ahead, so that a demotion only frees device memory.
    /// Off: a state is copied when it is demoted (at once), and after the first demotion the chunks the next one needs are held
    /// ahead.
    ahead: bool,
}

struct Lane {
    chain: Chain,
    state: Tier,
    used: u64,
    /// Q4-24: the version of the parked state.
    ver: u64,
    at: Instant,
    /// KV-1: its last request was a background one.
    bg: bool,
}

/// Q4-24: where a parked state is (a few lanes at a time: the variants' sizes do not matter).
#[allow(clippy::large_enum_variant)]
enum Tier {
    /// On the device; `copy`: its host copy, written or being written.
    Dev { p: Parked, copy: Option<HostCopy> },
    /// Only on the host (the chain's prompt-end checkpoint too).
    Host(HostParked),
    /// KV-1: on the device where it ran.
    Slot(StateSlot),
}

/// Q4-24: a host copy of a device-parked state, written on the copy stream before `done`.
struct HostCopy {
    h: HostParked,
    state: CopyState,
    done: GpuEvent,
}

impl HostCopy {
    /// Waits for its copies.
    fn settle(&mut self) -> Result<()> {
        if !self.state.complete {
            self.done.synchronize()?;
            self.state = self.state.completed();
        }
        Ok(())
    }
}

/// Q4-24: a host copy's version (the parked state's when the copy was queued) and whether its copies have completed. A copy
/// restores a lane only when both hold: complete, and of the lane's version now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyState {
    ver: u64,
    complete: bool,
}

impl CopyState {
    fn issued(ver: u64) -> Self {
        Self { ver, complete: false }
    }

    fn completed(self) -> Self {
        Self { complete: true, ..self }
    }

    fn restorable(self, ver: u64) -> bool {
        self.complete && self.ver == ver
    }
}

impl Lane {
    /// Device bytes it holds.
    fn bytes(&self) -> usize {
        match &self.state {
            Tier::Dev { p, .. } => p.bytes() + self.chain.bytes(),
            Tier::Slot(sl) => sl.bytes() + self.chain.bytes(),
            Tier::Host(_) => 0,
        }
    }

    /// Prompt tokens `prompt` would skip on it.
    fn hit(&self, prompt: &[u32]) -> usize {
        match &self.state {
            Tier::Dev { .. } | Tier::Slot(_) => self.chain.hit_of(prompt),
            Tier::Host(h) => self.chain.hit_with(prompt, h.has_chain_checkpoint()),
        }
    }

    fn on_device(&self) -> bool {
        !matches!(self.state, Tier::Host(_))
    }
}

/// A parked conversation unused for this many requests goes first when room is needed.
const PARK_STALE: u64 = 64;

/// Device bytes left free beside a new parked state (the next prompt-end checkpoint and other small allocations).
const PARK_SLACK: usize = 256 << 20;

/// Q4-23 / Q4-24: the lane that goes first when room is needed, of `(index, last use, held tokens)`: a stale one (unused for more
/// than PARK_STALE requests at `clock`) first, then the one holding the fewest tokens (the cheapest to prefill again).
fn first_to_go(clock: u64, lanes: impl Iterator<Item = (usize, u64, usize)>) -> Option<usize> {
    lanes.min_by_key(|&(_, used, held)| (clock.saturating_sub(used) <= PARK_STALE, held)).map(|(i, _, _)| i)
}

/// KV-1: rows mapped past what a request needs now, so that its decode seldom stops for a block.
const ROWS_AHEAD: usize = 4096;

/// KV-1: a decode round starts with at least this many rows mapped past the boundary (a round, and a forced end of thinking).
const ROWS_ROUND: usize = 256;

/// KV-1: whether a conversation is one of those that leave the block pool last: an interactive one that is not stale.
fn stays(clock: u64, used: u64, bg: bool) -> bool {
    !bg && clock.saturating_sub(used) <= PARK_STALE
}

/// KV-1: the device-parked conversation that leaves the block pool first, of `(index, last use, background)`: a background or stale
/// one before an interactive one ([`stays`]), then the least recently used.
fn first_out(clock: u64, lanes: impl Iterator<Item = (usize, u64, bool)>) -> Option<usize> {
    lanes.min_by_key(|&(_, used, bg)| (stays(clock, used, bg), used)).map(|(i, _, _)| i)
}

impl Park {
    /// KV-1: the session's K / V rows below `rows` mapped, parked conversations leaving the device for them as needed.
    fn grow(&mut self, s: &mut Session, rows: usize) -> Result<()> {
        while !s.reserve_rows(rows)? {
            if !self.demote_one(s)? {
                return Err(AstralError::Invalid(format!("the KV pool has no room for {rows} rows")));
            }
        }
        Ok(())
    }

    /// KV-1: a state for another conversation beside the session's, parked ones leaving the device for it. None when it does not
    /// fit even without them, or when only interactive ones are left to leave and the session's own is a background one: that one
    /// then goes to the host instead.
    fn fresh(&mut self, s: &mut Session) -> Result<Option<StateSlot>> {
        loop {
            if let Some(sl) = s.fresh_state()? {
                return Ok(Some(sl));
            }
            match self.victim(true).map(|i| &self.lanes[i]) {
                None => return Ok(None),
                Some(l) if self.bg && stays(self.clock, l.used, l.bg) => return Ok(None),
                Some(_) => self.demote_one(s)?,
            };
        }
    }

    /// Device bytes of the parked states (those let go of whose copies have not ended too).
    fn bytes(&self) -> usize {
        self.lanes.iter().map(Lane::bytes).sum::<usize>() + self.retiring.iter().map(|(p, _)| p.bytes()).sum::<usize>()
    }

    /// Q4-24: lanes on the device and their bytes; lanes on the host, host bytes in use and taken.
    fn stats(&self) -> ((usize, usize), (usize, usize, usize)) {
        let dev = self.lanes.iter().filter(|l| l.on_device()).count();
        let host = self.host.as_ref().map_or((0, 0, 0), |h| (self.lanes.len() - dev, h.hs.used(), h.hs.allocated()));
        ((dev, self.bytes()), host)
    }

    fn victim(&self, on_device: bool) -> Option<usize> {
        if self.pooled && on_device {
            return first_out(self.clock, self.lanes.iter().enumerate().filter(|(_, l)| l.on_device()).map(|(i, l)| (i, l.used, l.bg)));
        }
        first_to_go(self.clock, self.lanes.iter().enumerate().filter(|(_, l)| l.on_device() == on_device).map(|(i, l)| (i, l.used, l.chain.held())))
    }

    /// Moves device-parked states to the host (or drops them) until `need` more device bytes fit the budget; the states let go of
    /// are waited for only when nothing else can go.
    fn make_room(&mut self, s: &Session, need: usize) -> Result<()> {
        self.reap(false);
        while self.bytes() + need > self.budget {
            if !self.demote_one(s)? && !self.reap(true) {
                break;
            }
        }
        Ok(())
    }

    /// As [`Park::make_room`], until the device has `need` bytes free.
    fn free_device(&mut self, s: &Session, need: usize) -> Result<()> {
        self.reap(false);
        while s.device_free()? < need {
            if !self.demote_one(s)? && !self.reap(true) {
                break;
            }
        }
        Ok(())
    }

    /// Q4-24: frees the states let go of whose copies have ended (with `wait`: all, after waiting). Returns whether any was freed.
    fn reap(&mut self, wait: bool) -> bool {
        let Some(ht) = self.host.as_mut() else { return false };
        let n = self.retiring.len();
        let mut keep = Vec::new();
        for (p, c) in self.retiring.drain(..) {
            match if wait { c.done.synchronize().map(|()| true) } else { c.done.query() } {
                Ok(true) => {
                    drop(p);
                    c.h.release(&mut ht.hs);
                }
                Ok(false) => keep.push((p, c)),
                Err(e) => {
                    // The copy may still read p and write c.h: keep both (leaked) rather than free memory in use.
                    eprintln!("astral: host copy wait failed ({e}); its memory is kept");
                    std::mem::forget(p);
                    std::mem::forget(c);
                }
            }
        }
        self.retiring = keep;
        self.retiring.len() < n
    }

    /// Q4-24: free host bytes to hold ahead while a conversation was parked within the host tier's idle time (else none): with
    /// AHEAD the device budget (every device-parked state can be copied without taking a chunk), else, once the host tier is in
    /// use, the bytes of the state the next demotion takes.
    fn host_want(&self) -> usize {
        let Some(ht) = self.host.as_ref() else { return 0 };
        if !self.lanes.iter().any(|l| l.at.elapsed() < ht.idle) {
            return 0;
        }
        if ht.ahead {
            self.budget
        } else if ht.hs.allocated() > 0 {
            self.victim(true).map_or(0, |i| self.lanes[i].bytes())
        } else {
            0
        }
    }

    /// Q4-24: frees what [`Park::reap`] can without waiting, and takes host chunks ahead ([`HostStore::grow_ahead`]); a new chunk
    /// is started only with `spawn` (when a request starts).
    fn upkeep(&mut self, spawn: bool) {
        self.reap(false);
        let want = self.host_want();
        if let Some(ht) = self.host.as_mut() {
            ht.hs.grow_ahead(want, spawn);
        }
    }

    /// KV-2: up to `budget` more bytes of the state on its way to the host (`usize::MAX`: all of it, returning when done). A lane's
    /// finished copy goes to [`Park::copies`]; true when a running request's did (it stays in [`Park::out`]).
    fn pump_out(&mut self, budget: usize) -> Result<bool> {
        let (Some(o), Some(ht)) = (self.out.as_mut(), self.host.as_mut()) else { return Ok(false) };
        let done = if budget == usize::MAX { o.mv.flush(&mut ht.hs, &ht.copy).map(|()| true) } else { o.mv.pump(&mut ht.hs, &ht.copy, budget) };
        match (done, o.what) {
            (Ok(false), _) => Ok(false),
            (Ok(true), Goes::Run(_)) => Ok(true),
            (Ok(true), Goes::Lane(ver)) => {
                if let Some(o) = self.out.take() {
                    self.copies.push((ver, o.h));
                }
                Ok(false)
            }
            (Err(e), _) => {
                self.stop_out()?;
                Err(e)
            }
        }
    }

    /// KV-2: gives up the copy being written.
    fn stop_out(&mut self) -> Result<()> {
        if let (Some(mut o), Some(ht)) = (self.out.take(), self.host.as_mut()) {
            // On an error its host memory is kept: a copy may still write it.
            o.mv.stop(&ht.copy)?;
            o.h.release(&mut ht.hs);
        }
        Ok(())
    }

    /// KV-2: gives back the copies of lanes that run again or are gone.
    fn sweep(&mut self) -> Result<()> {
        let there = |v: u64, lanes: &[Lane]| lanes.iter().any(|l| l.ver == v && matches!(l.state, Tier::Slot(_)));
        if let Some(Goes::Lane(v)) = self.out.as_ref().map(|o| o.what)
            && !there(v, &self.lanes)
        {
            self.stop_out()?;
        }
        let (keep, gone): (Vec<_>, Vec<_>) = std::mem::take(&mut self.copies).into_iter().partition(|c| there(c.0, &self.lanes));
        self.copies = keep;
        if let Some(ht) = self.host.as_mut() {
            for (_, h) in gone {
                h.release(&mut ht.hs);
            }
        }
        Ok(())
    }

    fn copied(&self, l: &Lane) -> bool {
        self.copies.iter().any(|c| c.0 == l.ver)
    }

    /// Q4-24: whether upkeep has work in flight (a chunk being taken, a copy to wait for).
    fn busy(&self) -> bool {
        !self.retiring.is_empty() || self.host.as_ref().is_some_and(|h| h.hs.growing())
    }

    /// The device-parked state [`first_to_go`] picks off the device: to the host when the host tier holds it, else dropped. False
    /// when none is on the device.
    fn demote_one(&mut self, s: &Session) -> Result<bool> {
        match self.victim(true) {
            Some(i) => self.demote(s, i),
            None => Ok(false),
        }
    }

    /// Device-parked lane `i` off the device, as [`Park::demote_one`].
    fn demote(&mut self, s: &Session, i: usize) -> Result<bool> {
        let t = Instant::now();
        let moved = self.move_to_host(s, i);
        self.split_ms.0 += t.elapsed().as_secs_f64() * 1e3;
        if moved? {
            self.moves.0 += 1;
        } else {
            match self.lanes.remove(i) {
                Lane { state: Tier::Slot(sl), .. } => s.release_state(sl)?,
                l => self.release(l.state),
            }
            self.moves.1 += 1;
        }
        Ok(true)
    }

    /// Q4-24: lane `i` (on the device) to the host: its written-back copy when complete and of its version, else a copy now
    /// (host-parked lanes dropped for room). False when the host tier cannot hold it.
    fn move_to_host(&mut self, s: &Session, i: usize) -> Result<bool> {
        let ver = self.lanes[i].ver;
        if self.out.as_ref().is_some_and(|o| o.what == Goes::Lane(ver)) {
            self.pump_out(usize::MAX)?;
        }
        if let Some(k) = self.copies.iter().position(|c| c.0 == ver) {
            let (_, h) = self.copies.swap_remove(k);
            let lane = &mut self.lanes[i];
            drop(lane.chain.take_checkpoint());
            if let Tier::Slot(sl) = std::mem::replace(&mut lane.state, Tier::Host(h)) {
                s.release_copied(sl)?;
            }
            return Ok(true);
        }
        let Some(ht) = self.host.as_mut() else { return Ok(false) };
        let copy = match &mut self.lanes[i].state {
            Tier::Dev { copy, .. } => copy.take(),
            Tier::Slot(_) => None,
            Tier::Host(_) => return Ok(true),
        };
        let mut got = None;
        if let Some(mut c) = copy {
            c.settle()?;
            if c.state.restorable(ver) {
                got = Some(c.h);
            } else {
                c.h.release(&mut ht.hs);
            }
        }
        let h = match got {
            Some(h) => h,
            None => match self.copy_now(s, i)? {
                Some(h) => h,
                None => return Ok(false),
            },
        };
        let i = self.lanes.iter().position(|l| l.ver == ver).ok_or_else(|| AstralError::Invalid("host park: lane gone".into()))?;
        let lane = &mut self.lanes[i];
        drop(lane.chain.take_checkpoint());
        if let Tier::Slot(sl) = std::mem::replace(&mut lane.state, Tier::Host(h)) {
            s.release_state(sl)?;
        }
        Ok(true)
    }

    /// Q4-24: a host copy of device-parked lane `i`, made now (returns once done); host-parked lanes are dropped while the host tier
    /// has no room for it. None when it still has none.
    fn copy_now(&mut self, s: &Session, mut i: usize) -> Result<Option<HostParked>> {
        loop {
            let Some(ht) = self.host.as_mut() else { return Ok(None) };
            let lane = &self.lanes[i];
            let h = match &lane.state {
                Tier::Dev { p, .. } => s.park_to_host(p, lane.chain.checkpoint(), &mut ht.hs, &ht.copy, true)?,
                Tier::Slot(sl) => s.slot_to_host(sl, lane.chain.checkpoint(), &mut ht.hs, &ht.copy, true)?,
                Tier::Host(_) => return Ok(None),
            };
            if let Some(h) = h {
                ht.copy.synchronize()?;
                return Ok(Some(h));
            }
            // Q4-26: the shared prefixes go after the host-parked conversations.
            let Some(j) = self.victim(false) else {
                if self.drop_shared() {
                    continue;
                }
                return Ok(None);
            };
            self.discard(j);
            self.moves.1 += 1;
            if j < i {
                i -= 1;
            }
        }
    }

    /// Q4-24: the session's state straight to the host (when the device cannot hold it), host-parked lanes dropped for room.
    fn park_direct(&mut self, s: &mut Session, chain: &Chain) -> Result<Option<HostParked>> {
        loop {
            let Some(ht) = self.host.as_mut() else { return Ok(None) };
            if let Some(h) = s.park_host_direct(chain.checkpoint(), &mut ht.hs)? {
                return Ok(Some(h));
            }
            let Some(j) = self.victim(false) else {
                if self.drop_shared() {
                    continue;
                }
                return Ok(None);
            };
            self.discard(j);
            self.moves.1 += 1;
        }
    }

    /// Drops lane `j` (its host memory back once its copies are done).
    fn discard(&mut self, j: usize) {
        let l = self.lanes.remove(j);
        self.release(l.state);
    }

    /// Q4-26: drops the least recently used shared prefix; false when there is none.
    fn drop_shared(&mut self) -> bool {
        let free: Vec<usize> = (0..self.pool.len()).filter(|&j| self.pool[j].pins == 0).collect();
        let Some(j) = oldest(free.iter().map(|&j| self.pool[j].at)).map(|k| free[k]) else { return false };
        let e = self.pool.remove(j);
        if let Some(ht) = self.host.as_mut() {
            e.h.release(&mut ht.hs);
        }
        true
    }

    /// Q4-26: the session's state, which holds `prefix` (and nothing after it), stored as a shared prefix on the host unless one
    /// holds it already: past `pool_max` the least recently used goes first, and when the host tier has no room the oldest go
    /// (parked conversations stay). Returns whether it was stored.
    fn store(&mut self, s: &mut Session, prefix: &[u32]) -> Result<bool> {
        if self.pool_max == 0 || self.pool.iter().any(|e| e.tokens == prefix) {
            return Ok(false);
        }
        while self.pool.len() >= self.pool_max && self.drop_shared() {}
        loop {
            let Some(ht) = self.host.as_mut() else { return Ok(false) };
            if let Some(h) = s.park_host_direct(None, &mut ht.hs)? {
                self.pool.push(Shared { tokens: prefix.to_vec(), marks: prefix_marks(prefix), h, at: Instant::now(), hits: 0, pins: 0 });
                return Ok(true);
            }
            if !self.drop_shared() {
                return Ok(false);
            }
        }
    }

    /// Lets go of a parked state: a device one whose host copy is still being written goes once the copy ends ([`Park::reap`]).
    fn release(&mut self, t: Tier) {
        let Some(ht) = self.host.as_mut() else { return };
        match t {
            Tier::Dev { p, copy: Some(c) } => {
                self.retiring.push((p, c));
                self.reap(false);
            }
            Tier::Dev { copy: None, .. } | Tier::Slot(_) => {}
            Tier::Host(h) => h.release(&mut ht.hs),
        }
    }

    /// Q4-24: after a request: host copies of the device-parked states that have none (as far as the chunks held have room: no
    /// chunk is taken and nothing is dropped for them), queued on the copy stream. Returns how many.
    fn write_behind(&mut self, s: &Session) -> Result<usize> {
        let Some(ht) = self.host.as_mut().filter(|h| h.ahead) else { return Ok(0) };
        let mut n = 0;
        for l in &mut self.lanes {
            let Tier::Dev { p, copy } = &mut l.state else { continue };
            if copy.is_some() {
                continue;
            }
            let Some(h) = s.park_to_host(p, l.chain.checkpoint(), &mut ht.hs, &ht.copy, false)? else { break };
            let done = GpuEvent::new_untimed(&ht.ctx)?;
            done.record(&ht.copy)?;
            *copy = Some(HostCopy { h, state: CopyState::issued(l.ver), done });
            n += 1;
        }
        Ok(n)
    }

    /// Q4-24: drops host-parked conversations unused for the TTL, and more while the host's available memory is under half the
    /// floor; gives back host chunks empty for the idle time beyond what [`Park::host_want`] holds (all at once under that pressure).
    fn tidy(&mut self) {
        let want = self.host_want();
        let Some(ht) = self.host.as_ref() else { return };
        let (ttl, idle, press) = (ht.ttl, ht.idle, ht.press);
        let now = Instant::now();
        while let Some(j) = self.lanes.iter().position(|l| !l.on_device() && now.saturating_duration_since(l.at) >= ttl) {
            self.discard(j);
        }
        // Q4-26: a shared prefix unused for the TTL goes too.
        while self.pool.iter().any(|e| now.saturating_duration_since(e.at) >= ttl) && self.drop_shared() {}
        let low = || hostpark::mem_available().is_some_and(|m| m < press);
        // KV-2: copies of what is on the device too are the first to go.
        if let Some(ht) = self.host.as_mut().filter(|_| !self.copies.is_empty() && low()) {
            for (_, h) in self.copies.drain(..) {
                h.release(&mut ht.hs);
            }
        }
        while low() {
            match self.victim(false) {
                Some(j) => self.discard(j),
                None if self.drop_shared() => {}
                None => break,
            }
            if let Some(ht) = self.host.as_mut() {
                ht.hs.release_idle(Duration::ZERO, 0);
            }
        }
        if let Some(ht) = self.host.as_mut() {
            let (after, keep) = if low() { (Duration::ZERO, 0) } else { (idle, want) };
            ht.hs.release_idle(after, keep);
        }
    }
}

impl Drop for Park {
    /// Host copies may still run into chunks the drop frees.
    fn drop(&mut self) {
        if let Some(h) = &self.host {
            let _ = h.copy.synchronize();
            let _ = h.back.synchronize();
        }
    }
}

/// [`switch`]'s first half: parks the session's conversation of `n` tokens (on the device, else on the host, else it is dropped).
/// Returns what it did ("" for nothing).
fn park_held(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, n: usize) -> Result<&'static str> {
    let mut did = "";
    // The budget counts the lanes without the target (its buffers go once it is unparked below), but until then they are still
    // on the device: the copy must also fit in what the device has free now, with PARK_SLACK to spare. Lanes leave the device
    // (Q4-24: to the host when it has a tier) only when that lets it fit (the budget first, then the free memory).
    let need = s.park_bytes(n);
    if need <= park.budget && s.device_free()? + park.bytes() >= need + PARK_SLACK {
        park.make_room(s, need)?;
        park.free_device(s, need + PARK_SLACK)?;
    }
    park.ver += 1;
    let (ver, used, at) = (park.ver, park.clock, Instant::now());
    if park.bytes() + need <= park.budget && s.device_free()? >= need + PARK_SLACK {
        match s.park() {
            Ok(p) => {
                let chain = pc.take_chain()?;
                park.lanes.push(Lane { chain, state: Tier::Dev { p, copy: None }, used, ver, at, bg: park.bg });
                did = "parked";
            }
            Err(e) => eprintln!("astral: park of {n} tokens failed ({e}); the conversation is dropped"),
        }
    } else if park.host.is_some() {
        let chain = pc.take_chain()?;
        match park.park_direct(s, &chain) {
            Ok(Some(h)) => {
                let mut chain = chain;
                drop(chain.take_checkpoint());
                park.lanes.push(Lane { chain, state: Tier::Host(h), used, ver, at, bg: park.bg });
                did = "parked-host";
            }
            Ok(None) => eprintln!("astral: no host room to park {n} tokens; the conversation is dropped"),
            Err(e) => eprintln!("astral: host park of {n} tokens failed ({e}); the conversation is dropped"),
        }
    }
    Ok(did)
}

/// Q4-23: before `prompt`'s prefix lookup. Unparks the parked conversation that `prompt` continues (when it skips more than the
/// session's own state would), and first parks the session's conversation when the request would leave at least `min` of its
/// tokens. Returns what it did ("" for nothing). Q4-24: a state that does not fit the device goes to the host tier instead of being
/// dropped, and a host-parked conversation comes back from there.
fn switch(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, prompt: &[u32]) -> Result<&'static str> {
    park.clock += 1;
    park.moves = (0, 0);
    park.split_ms = (0.0, 0.0);
    park.upkeep(true);
    let here = pc.hit(prompt);
    let best = park.lanes.iter().enumerate().map(|(i, l)| (l.hit(prompt), i)).filter(|&(h, _)| h > here).max();
    // Q4-26: a shared prefix the prompt extends, when it skips more than the session's state and the parked conversations would.
    let shared = longest_prefix(park.pool.iter().map(|e| e.tokens.as_slice()), prompt).filter(|&(h, _)| h > here && best.is_none_or(|(b, _)| h > b));
    let best = if shared.is_some() { None } else { best };
    let held = pc.parkable(s);
    let lose = held.map_or(0, |n| n.saturating_sub(here));
    let keep = held.is_some() && lose >= park.min && (best.is_some() || shared.is_some() || here < park.min);
    if best.is_none() && shared.is_none() && !keep {
        return Ok("");
    }
    let target = best.map(|(_, i)| park.lanes.remove(i));
    if park.pooled {
        return switch_pool(s, pc, park, held.filter(|_| keep), target, shared.map(|(_, i)| i));
    }
    let mut did = "";
    if keep && let Some(n) = held {
        match park_held(s, pc, park, n) {
            Ok(d) => did = d,
            Err(e) => {
                // The target stays parked: only its unpark below takes its device or host memory over.
                park.lanes.extend(target);
                return Err(e);
            }
        }
    }
    if let Some(mut l) = target {
        // The session's own conversation (if not parked) is overwritten from here.
        match pc.take_chain() {
            Ok(c) => drop(c),
            Err(e) => {
                park.lanes.push(l);
                return Err(e);
            }
        }
        match l.state {
            Tier::Dev { p, copy } => {
                let r = s.unpark(&p, l.chain.checkpoint_mut());
                // The conversation runs on from here: its host copy is out of date (and given back once written).
                park.release(Tier::Dev { p, copy });
                if let Err(e) = r {
                    s.reset()?;
                    eprintln!("astral: unpark failed ({e}); cold start");
                    return Ok("unpark-failed");
                }
                did = if did.is_empty() { "unparked" } else { "switched" };
            }
            Tier::Host(h) => {
                let Some(ht) = park.host.as_mut() else { return Err(AstralError::Invalid("host-parked lane without a host tier".into())) };
                let mut ck = None;
                let t = Instant::now();
                let r = s.unpark_host(&h, &ht.hs, &mut ck);
                park.split_ms.1 = t.elapsed().as_secs_f64() * 1e3;
                h.release(&mut ht.hs);
                if let Err(e) = r {
                    s.reset()?;
                    eprintln!("astral: unpark from the host failed ({e}); cold start");
                    return Ok("unpark-failed");
                }
                l.chain.put_checkpoint(ck);
                did = if did.is_empty() { "unparked-host" } else { "switched-host" };
            }
            Tier::Slot(_) => return Err(AstralError::Invalid("a pooled lane without a KV pool".into())),
        }
        pc.put_chain(l.chain)?;
    } else if let Some((_, i)) = shared {
        // Q4-26: a copy of the shared prefix (it stays in the pool); the conversation continues from its end.
        drop(pc.take_chain()?);
        let Some(ht) = park.host.as_mut() else { return Err(AstralError::Invalid("a shared prefix without a host tier".into())) };
        let e = &mut park.pool[i];
        let mut ck = None;
        let t = Instant::now();
        let r = s.unpark_host(&e.h, &ht.hs, &mut ck);
        park.split_ms.1 = t.elapsed().as_secs_f64() * 1e3;
        drop(ck);
        if let Err(err) = r {
            s.reset()?;
            eprintln!("astral: shared prefix restore failed ({err}); cold start");
            return Ok("unpark-failed");
        }
        e.at = Instant::now();
        e.hits += 1;
        pc.put_chain(Chain::prefix(e.tokens.clone()))?;
        did = if did.is_empty() { "pool" } else { "switched-pool" };
    }
    Ok(did)
}

/// KV-1 (`ASTRAL_Q4_KVPOOL`): [`switch`] once it knows what to do, with states in the block pool: `keep` (its tokens) parks the
/// session's conversation where it is; then the session runs on `target`'s state, on the shared prefix `shared`, or on an empty one.
/// Only a conversation coming from or going to the host is copied.
fn switch_pool(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, keep: Option<usize>, target: Option<Lane>, shared: Option<usize>) -> Result<&'static str> {
    // The state the session goes on with: the target's own, a fresh one beside a kept conversation, or (None) the current one.
    let (mut lane, mut next, mut from_host) = (None, None, None);
    match target {
        Some(Lane { chain, state: Tier::Slot(sl), .. }) => (lane, next) = (Some(chain), Some(sl)),
        Some(Lane { chain, state: Tier::Host(h), .. }) => (lane, from_host) = (Some(chain), Some(h)),
        Some(Lane { state: Tier::Dev { .. }, .. }) => return Err(AstralError::Invalid("a copied lane with a KV pool".into())),
        None => {}
    }
    let on_device = next.is_some();
    let mut did = "";
    if keep.is_some() && next.is_none() {
        next = park.fresh(s)?;
    }
    let old = pc.take_chain()?;
    match (keep, next) {
        (Some(_), Some(sl)) => {
            let sl = s.swap_state(sl)?;
            park.ver += 1;
            park.lanes.push(Lane { chain: old, state: Tier::Slot(sl), used: park.clock, ver: park.ver, at: Instant::now(), bg: park.bg });
            did = "parked";
        }
        (None, Some(sl)) => {
            drop(old);
            let sl = s.swap_state(sl)?;
            s.release_state(sl)?;
        }
        (Some(n), None) => {
            // No room for a second state (or not before an interactive one left): to the host, as without a pool.
            park.ver += 1;
            match park.park_direct(s, &old) {
                Ok(Some(h)) => {
                    let mut chain = old;
                    drop(chain.take_checkpoint());
                    park.lanes.push(Lane { chain, state: Tier::Host(h), used: park.clock, ver: park.ver, at: Instant::now(), bg: park.bg });
                    did = "parked-host";
                }
                Ok(None) => eprintln!("astral: no host room to park {n} tokens; the conversation is dropped"),
                Err(e) => eprintln!("astral: host park of {n} tokens failed ({e}); the conversation is dropped"),
            }
        }
        (None, None) => drop(old),
    }
    if let Some(chain) = lane {
        did = match (on_device, did.is_empty()) {
            (true, true) => "unparked",
            (true, false) => "switched",
            (false, true) => "unparked-host",
            (false, false) => "switched-host",
        };
        match from_host {
            Some(h) => {
                if !lane_back(s, pc, park, chain, h)? {
                    return Ok("unpark-failed");
                }
            }
            None => pc.put_chain(chain)?,
        }
    } else if let Some(i) = shared {
        let tokens = park.pool[i].tokens.clone();
        if !shared_back(s, pc, park, tokens)? {
            return Ok("unpark-failed");
        }
        did = if did.is_empty() { "pool" } else { "switched-pool" };
    }
    Ok(did)
}

/// KV-1: the host-parked conversation `h` (its history `chain`) back into the session's state. False when that failed: the state is then
/// an empty one.
fn lane_back(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, mut chain: Chain, h: HostParked) -> Result<bool> {
    let t = Instant::now();
    let mut ck = None;
    let r = park.grow(s, h.pos() as usize).and_then(|()| match &park.host {
        Some(ht) => s.unpark_host(&h, &ht.hs, &mut ck),
        None => Err(AstralError::Invalid("host-parked lane without a host tier".into())),
    });
    park.split_ms.1 = t.elapsed().as_secs_f64() * 1e3;
    if let Some(ht) = park.host.as_mut() {
        h.release(&mut ht.hs);
    }
    if let Err(e) = r {
        s.reset()?;
        eprintln!("astral: unpark from the host failed ({e}); cold start");
        return Ok(false);
    }
    chain.put_checkpoint(ck);
    pc.put_chain(chain)?;
    Ok(true)
}

/// Q4-26 / KV-1: a copy of the shared prefix `tokens` (it stays in the pool) into the session's state; the conversation continues from its
/// end. False when that failed, as [`lane_back`]. Making room may drop shared prefixes, the least recently used first: this one is marked
/// used before, and looked up again after.
fn shared_back(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, tokens: Vec<u32>) -> Result<bool> {
    let t = Instant::now();
    let rows = tokens.len();
    if let Some(e) = park.pool.iter_mut().find(|e| e.tokens == tokens) {
        e.at = t;
    }
    let room = park.grow(s, rows);
    let mut ck = None;
    let r = room.and_then(|()| match (park.pool.iter_mut().find(|e| e.tokens == tokens), &park.host) {
        (Some(e), Some(ht)) => {
            e.hits += 1;
            s.unpark_host(&e.h, &ht.hs, &mut ck)
        }
        _ => Err(AstralError::Invalid("the shared prefix was dropped for room".into())),
    });
    park.split_ms.1 = t.elapsed().as_secs_f64() * 1e3;
    drop(ck);
    if let Err(err) = r {
        s.reset()?;
        eprintln!("astral: shared prefix restore failed ({err}); cold start");
        return Ok(false);
    }
    pc.put_chain(Chain::prefix(tokens))?;
    Ok(true)
}

/// KV-1: before a decode round: rows mapped past the boundary (nothing without a pool, or while enough are).
fn round_room(park: &mut Option<Park>, s: &mut Session) -> Result<()> {
    if let Some(p) = park.as_mut().filter(|p| p.pooled) {
        let (at, cap) = (s.committed() as usize, s.capacity as usize);
        if s.rows_ready() < (at + ROWS_ROUND).min(cap) {
            p.grow(s, at + ROWS_AHEAD)?;
        }
    }
    Ok(())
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
            eprintln!("astral: shared prefix pool: up to {n} prefixes (a prompt's leading system turns, at least {} tokens) on the host tier", p.pool_min);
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
        gpu_sample: flag("ASTRAL_Q4_GPU_SAMPLE"),
        spec_sample: flag("ASTRAL_Q4_SPEC_SAMPLE"),
        spec_lead,
        draft_temp,
        park,
        log_tokens,
        log_rounds,
        lookup,
        known: VecDeque::new(),
        turns,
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

/// KV-2: where the state of a running request is.
enum Place {
    /// The session runs on it.
    Here,
    /// On the device, between its turns.
    Aside(Box<Kept>),
    /// On the device, on its way to the host ([`Park::out`]): no turns.
    Leaving(Box<Kept>),
    /// On the host, until the block pool has room for it again.
    Host(Box<(HostParked, Held)>),
    /// On its way from the host: no turns yet.
    Coming(Box<Coming>),
}

/// KV-2: a state being filled from the host while others run.
struct Coming {
    slot: StateSlot,
    held: Held,
    ck: Option<Checkpoint>,
    from: From,
    mv: HostMove,
    t: Instant,
}

/// KV-2: what it is filled from: a conversation of its own, or a shared prefix (pinned meanwhile), by its tokens.
enum From {
    Own(HostParked),
    Shared(Vec<u32>),
}

struct Kept {
    slot: StateSlot,
    held: Held,
}

/// What a round needs of the engine's settings.
#[derive(Clone, Copy)]
struct Knobs {
    block: u64,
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
    let k = Knobs { block: b.block as u64, spec_sample: b.spec_sample, spec_lead: b.spec_lead, draft_temp: b.draft_temp, lookup: b.lookup };
    let (job, st) = (&a.job, &mut a.st);
    let fin = match &mut a.ph {
        Phase::Prefill(p) => match p.launch(&mut b.s, &mut b.pc, &mut b.park, job, st, gate)? {
            Launched::More => return Ok(None),
            Launched::Stopped => return Ok(Some("cancelled")),
            Launched::Done => {
                let mut db = SessionDecode { s: &mut b.s, pc: &mut b.pc, park: &mut b.park, gpu_sample: b.gpu_sample };
                let d = Decode::start(&mut db, job, st, k, p.t0)?;
                let r = (d.fin, d.td);
                a.ph = Phase::Decode(d);
                r
            }
        },
        Phase::Decode(d) => {
            let mut db = SessionDecode { s: &mut b.s, pc: &mut b.pc, park: &mut b.park, gpu_sample: b.gpu_sample };
            d.round(&mut db, job, st, k)?;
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

fn no_pool() -> AstralError {
    AstralError::Invalid("sessions taking turns need the KV pool, parking and the prefix cache".into())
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

/// KV-2: whether it can take a turn.
fn runs(a: &Active) -> bool {
    matches!(a.place, Place::Here | Place::Aside(_))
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

fn level(run: &[Active], class: Class) -> f64 {
    run.iter().filter(|a| a.job.class == class && runs(a)).map(|a| a.vt).min_by(f64::total_cmp).unwrap_or(0.0)
}

fn index(run: &[Active], id: u64) -> Option<usize> {
    run.iter().position(|a| a.id == id)
}

/// KV-2: the request `id` is over; the finished conversation is parked when another one's turn comes ([`enter`]).
fn end_turns(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>, id: u64, result: Result<&'static str>) {
    if let Err(e) = &result {
        eprintln!("astral: a request among {} failed: {e}", run.len());
    }
    if run.iter().any(|a| a.id == id && matches!(a.place, Place::Aside(_))) && !activate(b, run, id) {
        return;
    }
    let Some(i) = index(run, id) else { return };
    let mut a = run.remove(i);
    let gone = match std::mem::replace(&mut a.place, Place::Here) {
        Place::Here | Place::Aside(_) => None,
        Place::Host(p) => Some((None, p.1, Some(p.0))),
        Place::Leaving(k) => {
            if let Some(Err(e)) = b.park.as_mut().map(Park::stop_out) {
                eprintln!("astral: {e}");
            }
            Some((Some(k.slot), k.held, None))
        }
        Place::Coming(c) => {
            let Coming { slot, held, ck, from, mut mv, .. } = *c;
            if let Some(Err(e)) = b.park.as_ref().and_then(|p| p.host.as_ref()).map(|ht| mv.stop(&ht.back)) {
                eprintln!("astral: {e}");
            }
            drop(ck);
            Some((Some(slot), held, came_from(b.park.as_mut(), from)))
        }
    };
    if let Some((slot, held, h)) = gone {
        if let (Some(h), Some(ht)) = (h, b.park.as_mut().and_then(|p| p.host.as_mut())) {
            h.release(&mut ht.hs);
        }
        if let Some(Err(e)) = b.pc.as_mut().map(|pc| pc.chain_of(held)) {
            eprintln!("astral: {e}");
        }
        if let Some(Err(e)) = slot.map(|sl| b.s.release_state(sl)) {
            eprintln!("astral: {e}");
        }
        drop_turn(b, a, result);
        return;
    }
    let failed = result.is_err();
    if let Some(p) = b.park.as_mut() {
        p.bg = a.job.class == Class::Background;
    }
    finish(b, &mut a, result);
    if failed && let Err(e) = b.s.reset() {
        // An open step or a poisoned state ends with it, so that another conversation can take the session over.
        eprintln!("astral: reset after a failed request: {e}");
    }
    after_job(b, rx);
    let next = run.iter().find(|a| matches!(a.place, Place::Aside(_))).map(|a| a.id);
    if let Some(id) = next {
        activate(b, run, id);
    }
}

/// KV-2: a shared prefix is no longer read for one request; a conversation of its own is the caller's to give back.
fn came_from(park: Option<&mut Park>, from: From) -> Option<HostParked> {
    match from {
        From::Own(h) => Some(h),
        From::Shared(tokens) => {
            if let Some(e) = park.and_then(|p| p.pool.iter_mut().find(|e| e.tokens == tokens)) {
                e.pins = e.pins.saturating_sub(1);
            }
            None
        }
    }
}

/// KV-2: ends a request whose state is gone or was never the session's.
fn drop_turn(b: &Backend, a: Active, result: Result<&'static str>) {
    trace_end(b, &a.job, result.as_ref().ok().copied().unwrap_or("error"), &a.st, 0);
    if let Err(e) = result {
        eprintln!("astral: a request failed without a state: {e}");
        let _ = a.job.tx.send(Event::Error(e.to_string()));
    }
}

/// KV-2: the session runs on `slot` and `held` from here. What it ran on waits aside when it is a running request's; a finished
/// conversation's is parked where it is when a later request can continue it.
fn enter(b: &mut Backend, run: &mut [Active], mut slot: StateSlot, mut held: Held) -> Result<()> {
    let (Some(pc), Some(park)) = (b.pc.as_mut(), b.park.as_mut()) else { return Err(no_pool()) };
    if let Some(a) = run.iter_mut().find(|a| matches!(a.place, Place::Here)) {
        b.s.exchange_state(&mut slot)?;
        pc.exchange(&mut held);
        a.place = Place::Aside(Box::new(Kept { slot, held }));
        return Ok(());
    }
    let keep = pc.parkable(&b.s).is_some() || pc.rewindable(&b.s);
    let old = b.s.swap_state(slot)?;
    pc.exchange(&mut held);
    let chain = pc.chain_of(held)?;
    if keep {
        park.ver += 1;
        park.lanes.push(Lane { chain, state: Tier::Slot(old), used: park.clock, ver: park.ver, at: Instant::now(), bg: park.bg });
    } else {
        drop(chain);
        b.s.release_state(old)?;
    }
    Ok(())
}

/// KV-2: the session runs on the state of `id`, which is on the device. False when that failed: the request is then over (its client told).
fn activate(b: &mut Backend, run: &mut Vec<Active>, id: u64) -> bool {
    let Some(i) = index(run, id) else { return false };
    let mut a = run.remove(i);
    let r = match std::mem::replace(&mut a.place, Place::Here) {
        Place::Here => Ok(()),
        Place::Aside(k) => enter(b, run, k.slot, k.held),
        p => {
            a.place = p;
            run.push(a);
            return false;
        }
    };
    match r {
        Ok(()) => {
            run.push(a);
            true
        }
        Err(e) => {
            drop_turn(b, a, Err(e));
            false
        }
    }
}

/// KV-2: the running request `id`, between its turns, leaves the device for the host until there is room again. False when the host has no
/// room for it either (nothing changed then).
fn set_aside(b: &mut Backend, run: &mut [Active], id: u64) -> Result<bool> {
    let (Some(pc), Some(park)) = (b.pc.as_mut(), b.park.as_mut()) else { return Err(no_pool()) };
    let Some(a) = run.iter_mut().find(|a| a.id == id) else { return Ok(false) };
    let Place::Aside(k) = &mut a.place else { return Ok(false) };
    b.s.settle_slots(&mut [&mut k.slot])?;
    let h = loop {
        let Some(ht) = park.host.as_mut() else { return Ok(false) };
        if let Some(h) = b.s.slot_to_host(&k.slot, k.held.checkpoint(), &mut ht.hs, &ht.copy, true)? {
            ht.copy.synchronize()?;
            break h;
        }
        match park.victim(false) {
            Some(j) => park.discard(j),
            None if park.drop_shared() => {}
            None => return Ok(false),
        }
    };
    if let Place::Aside(k) = std::mem::replace(&mut a.place, Place::Here) {
        // The marks are of a run that ends here; the checkpoint is in the host copy.
        let mut chain = pc.chain_of(k.held)?;
        drop(chain.take_checkpoint());
        a.place = Place::Host(Box::new((h, Held::of(chain))));
        b.s.release_state(k.slot)?;
    }
    a.since = Some(Instant::now());
    a.st.suspends.0 += 1;
    Ok(true)
}

/// KV-2: the parked conversation that leaves the device last, after running background requests: the interactive one used last, while
/// no interactive request runs or asks.
fn firm(park: &Park, run: &[Active], class: Class) -> Option<usize> {
    let stay = |l: &Lane| l.on_device() && stays(park.clock, l.used, l.bg);
    let idle = class != Class::Interactive && !run.iter().any(|a| a.job.class == Class::Interactive);
    park.lanes.iter().enumerate().filter(|(_, l)| idle && stay(l)).max_by_key(|(_, l)| l.used).map(|(i, _)| i)
}

/// KV-2: the parked conversation on the device that leaves first, short of the [`firm`] one; with `copied` of those with a complete host
/// copy, which leave without one being made.
fn spare_lane(park: &Park, run: &[Active], class: Class, copied: bool) -> Option<usize> {
    let last = firm(park, run, class);
    let of = park.lanes.iter().enumerate().filter(|&(i, l)| l.on_device() && Some(i) != last && park.copied(l) == copied);
    first_out(park.clock, of.map(|(i, l)| (i, l.used, l.bg)))
}

/// KV-2: one conversation off the device, for a request of the class: parked ones first ([`first_out`]) up to the [`firm`] one, then
/// running background requests (the newest first), then the firm one, then, for an interactive request, the newest other
/// interactive one. False when there is none.
fn space(b: &mut Backend, run: &mut [Active], class: Class) -> Result<bool> {
    if b.park.as_ref().is_some_and(|p| p.out.as_ref().is_some_and(|o| matches!(o.what, Goes::Run(_)))) {
        go_out(b, run, usize::MAX)?;
        return Ok(true);
    }
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    if let Some(i) = spare_lane(park, run, class, true).or_else(|| spare_lane(park, run, class, false)) {
        return park.demote(&b.s, i);
    }
    let lane = park.victim(true);
    let newest = |run: &[Active], c: Class| run.iter().filter(|a| a.job.class == c && matches!(a.place, Place::Aside(_))).map(|a| a.id).max();
    if let Some(id) = newest(run, Class::Background)
        && set_aside(b, run, id)?
    {
        return Ok(true);
    }
    if lane.is_some() {
        return b.park.as_mut().ok_or_else(no_pool)?.demote_one(&b.s);
    }
    match newest(run, Class::Interactive).filter(|_| class == Class::Interactive) {
        Some(id) => set_aside(b, run, id),
        None => Ok(false),
    }
}

/// KV-2: the session's K / V rows below `rows` mapped, others leaving the device for them ([`space`]); false when that does not suffice.
fn make_rows(b: &mut Backend, run: &mut [Active], rows: usize, class: Class) -> Result<bool> {
    while !b.s.reserve_rows(rows)? {
        if !space(b, run, class)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// KV-2: pool room for the session's device checkpoint while it has none. Without it the checkpoint is made beside the pool, which
/// works but takes device memory nobody counted: only when nothing can leave.
fn make_checkpoint_room(b: &mut Backend, run: &mut [Active], class: Class) -> Result<()> {
    while !b.pc.as_ref().is_some_and(PrefixCache::has_checkpoint) && b.s.pool_bytes().0 < b.s.pool_fixed().0 {
        if !space(b, run, class)? {
            eprintln!("astral: no pool room for a checkpoint; it is made beside the pool");
            break;
        }
    }
    Ok(())
}

/// KV-2: an empty state beside the others, as [`make_rows`].
fn make_state(b: &mut Backend, run: &mut [Active], class: Class) -> Result<Option<StateSlot>> {
    loop {
        if let Some(sl) = b.s.fresh_state()? {
            return Ok(Some(sl));
        }
        if !space(b, run, class)? {
            return Ok(None);
        }
    }
}

/// KV-2: pool bytes a request of the class can get now: the free ones and those of what [`space`] would move for it, except that a new
/// background request moves no running one and not the [`firm`] conversation; less what the running ones on the device still take: rows
/// to grow by, and the checkpoint of one that has none yet (it is made in the prefill). With `copied`, of the parked ones only those
/// with a host copy; without the one at `own`.
fn room(b: &Backend, run: &[Active], class: Class, copied: bool, own: Option<usize>) -> usize {
    let Some(park) = b.park.as_ref() else { return 0 };
    let any = class == Class::Interactive;
    let last = firm(park, run, class);
    let lanes: usize = park.lanes.iter().enumerate().filter(|&(i, l)| Some(i) != last && Some(i) != own && (!copied || park.copied(l))).map(|(_, l)| l.bytes()).sum();
    let aside = |a: &Active| match &a.place {
        Place::Aside(k) if any && a.job.class == Class::Background => k.slot.bytes(),
        _ => 0,
    };
    let (ck, rows) = (b.s.pool_fixed().0, b.s.pool_need(ROWS_AHEAD) - b.s.pool_need(0));
    let takes = |a: &Active| match &a.place {
        Place::Here => rows + if b.pc.as_ref().is_some_and(PrefixCache::has_checkpoint) { 0 } else { ck },
        Place::Aside(k) => rows + if k.held.checkpoint().is_some() { 0 } else { ck },
        Place::Coming(c) => rows + if c.ck.is_some() { 0 } else { ck },
        Place::Host(_) | Place::Leaving(_) => 0,
    };
    let growth: usize = run.iter().map(takes).sum();
    (b.s.pool_bytes().0 + lanes + run.iter().map(aside).sum::<usize>()).saturating_sub(growth)
}

/// KV-2: whether a request of the class that needs `need` pool bytes has them; of a new one, whose prompt is `prompt`, those of the parked
/// conversation it continues are its already. A background one that would stop running ones for copies waits until those are written
/// between their turns ([`write_ahead`]).
fn enough(b: &Backend, run: &[Active], class: Class, need: usize, prompt: &[u32]) -> bool {
    let (Some(t), Some(park)) = (b.turns.as_ref(), b.park.as_ref()) else { return false };
    let copied = class == Class::Background && !t.at_once && run.iter().any(runs);
    if need <= room(b, run, class, copied, None) {
        return true;
    }
    let own = park.lanes.iter().enumerate().filter(|(_, l)| l.on_device()).map(|(i, l)| (l.hit(prompt), i)).filter(|&(h, _)| h > 0).max().map(|(_, i)| i);
    let need = need.saturating_sub(own.map_or(0, |i| park.lanes[i].bytes()));
    if own.is_some() && need <= room(b, run, class, copied, own) {
        return true;
    }
    if copied && need <= room(b, run, class, false, own) {
        t.short.set(true);
    }
    false
}

/// KV-2: takes jobs from the queue while one may run beside those running: at most [`Turns::max`], a place always left for an
/// interactive one, and only when its prompt has room.
fn admit(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>) {
    let max = b.turns.as_ref().map_or(1, |t| t.max);
    while !run.is_empty() && run.len() < max {
        let bg = run.iter().filter(|a| a.job.class == Class::Background).count();
        let fits = |j: &Job| {
            let bgj = j.class == Class::Background;
            !(bgj && bg + 1 >= max) && enough(b, run, j.class, b.s.pool_need(j.prompt.len() + ROWS_AHEAD), &j.prompt)
        };
        let Some(job) = rx.try_recv(fits) else { return };
        if over_already(b, &job) {
            continue;
        }
        let mut a = new_turn(b, run, job);
        match begin_beside(b, run, &mut a) {
            Ok(()) => run.push(a),
            Err(e) if a.began => {
                finish(b, &mut a, Err(e));
                if let Err(e) = b.s.reset() {
                    eprintln!("astral: reset after a failed request: {e}");
                }
                after_job(b, rx);
            }
            Err(e) => drop_turn(b, a, Err(e)),
        }
    }
}

/// KV-2: [`begin`] beside running requests: the session goes over to a state for `a` (the parked conversation its prompt continues, a
/// shared prefix, or an empty one).
fn begin_beside(b: &mut Backend, run: &mut [Active], a: &mut Active) -> Result<()> {
    let t = Instant::now();
    let class = a.job.class;
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    park.clock += 1;
    (park.moves, park.split_ms) = ((0, 0), (0.0, 0.0));
    park.upkeep(true);
    let best = park.lanes.iter().enumerate().map(|(i, l)| (l.hit(&a.job.prompt), i)).filter(|&(h, _)| h > 0).max();
    let shared = longest_prefix(park.pool.iter().map(|e| e.tokens.as_slice()), &a.job.prompt).filter(|&(h, _)| best.is_none_or(|(b, _)| h > b));
    // Taken out before room is made, so that it does not go for it.
    let lane = best.filter(|_| shared.is_none()).map(|(_, i)| park.lanes.remove(i));
    park.sweep()?;
    match (lane, shared) {
        (Some(Lane { chain, state: Tier::Slot(sl), .. }), _) => {
            a.st.park = "switched";
            enter(b, run, sl, Held::of(chain))?;
        }
        (Some(Lane { chain, state: Tier::Host(h), .. }), _) => return come(b, run, a, From::Own(h), Held::of(chain), t),
        (Some(_), _) => return Err(AstralError::Invalid("a copied lane with a KV pool".into())),
        (None, Some((_, i))) => {
            let e = &mut park.pool[i];
            (e.at, e.pins, e.hits) = (t, e.pins + 1, e.hits + 1);
            let tokens = e.tokens.clone();
            return come(b, run, a, From::Shared(tokens.clone()), Held::of(Chain::prefix(tokens)), t);
        }
        (None, None) => {
            let slot = make_state(b, run, class)?.ok_or_else(no_room)?;
            enter(b, run, slot, Held::default())?;
        }
    }
    a.st.park_ms = t.elapsed().as_secs_f64() * 1e3;
    open_turn(b, run, a)
}

fn no_room() -> AstralError {
    AstralError::Invalid("the KV pool has no room for the request".into())
}

/// KV-2: a state for `rows` rows and a checkpoint beside the others, as [`make_state`].
fn make_slot(b: &mut Backend, run: &mut [Active], rows: usize, class: Class) -> Result<Option<StateSlot>> {
    let Some(mut sl) = make_state(b, run, class)? else { return Ok(None) };
    while !b.s.reserve_slot_rows(&mut sl, rows)? {
        if !space(b, run, class)? {
            b.s.release_state(sl)?;
            return Ok(None);
        }
    }
    while b.s.pool_bytes().0 < b.s.pool_fixed().0 && space(b, run, class)? {}
    Ok(Some(sl))
}

/// KV-2: `a` gets a state filled from the host between the others' turns ([`move_along`]); its first turn sets up its prefill.
fn come(b: &mut Backend, run: &mut [Active], a: &mut Active, from: From, held: Held, t: Instant) -> Result<()> {
    let pos = match &from {
        From::Own(h) => h.pos() as usize,
        From::Shared(tokens) => tokens.len(),
    };
    let made = make_slot(b, run, pos.max(a.job.prompt.len()) + ROWS_AHEAD, a.job.class).and_then(|s| s.ok_or_else(no_room));
    let planned = made.and_then(|slot| {
        let h = match &from {
            From::Own(h) => Some(h),
            From::Shared(tokens) => b.park.as_ref().and_then(|p| p.pool.iter().find(|e| &e.tokens == tokens)).map(|e| &e.h),
        };
        let r = h.ok_or_else(no_pool).and_then(|h| b.s.slot_from_host_later(&slot, h));
        Ok((slot, r))
    });
    match planned {
        Ok((slot, Ok(Some((mv, ck))))) => {
            a.st.park = if matches!(from, From::Own(_)) { "switched-host" } else { "switched-pool" };
            a.st.park_ms = t.elapsed().as_secs_f64() * 1e3;
            a.opened = false;
            a.place = Place::Coming(Box::new(Coming { slot, held, ck, from, mv, t }));
            return Ok(());
        }
        Ok((slot, r)) => {
            // The request can still start from nothing.
            if let (Some(h), Some(ht)) = (came_from(b.park.as_mut(), from), b.park.as_mut().and_then(|p| p.host.as_mut())) {
                h.release(&mut ht.hs);
            }
            eprintln!("astral: no way back from the host ({}); cold start", r.err().map_or("no room for a checkpoint".into(), |e| e.to_string()));
            a.st.park = "unpark-failed";
            enter(b, run, slot, Held::default())?;
        }
        Err(e) => {
            if let (Some(h), Some(ht)) = (came_from(b.park.as_mut(), from), b.park.as_mut().and_then(|p| p.host.as_mut())) {
                h.release(&mut ht.hs);
            }
            return Err(e);
        }
    }
    open_turn(b, run, a)
}

/// KV-2: `a`'s prefill set up on its state, which the session runs on: [`begin`]'s second half.
fn open_turn(b: &mut Backend, run: &mut [Active], a: &mut Active) -> Result<()> {
    (a.began, a.opened) = (true, true);
    let class = a.job.class;
    let (n, how) = b.pc.as_mut().ok_or_else(no_pool)?.begin(&mut b.s, &a.job.prompt)?;
    let t = Instant::now();
    if !make_rows(b, run, a.job.prompt.len() + ROWS_AHEAD, class)? {
        return Err(no_room());
    }
    let (st, park) = (&mut a.st, b.park.as_ref().ok_or_else(no_pool)?);
    st.grow_ms = t.elapsed().as_secs_f64() * 1e3;
    ((st.lanes, st.host), st.moves) = (park.stats(), park.moves);
    st.split_ms.0 = park.split_ms.0;
    (st.reuse, st.reused) = (how, n);
    st.begin_ms = st.t_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    a.ph = Phase::Prefill(Prefill::new(Some(park), &a.job, n));
    Ok(())
}

/// KV-2: up to `budget` more bytes of the state on its way to the host; a running request's waits there once it is complete.
fn go_out(b: &mut Backend, run: &mut [Active], budget: usize) -> Result<()> {
    let (Some(pc), Some(park)) = (b.pc.as_mut(), b.park.as_mut()) else { return Err(no_pool()) };
    let r = park.pump_out(budget);
    if let Ok(true) = r
        && let Some(o) = park.out.take()
        && let Some(a) = run.iter_mut().find(|a| o.what == Goes::Run(a.id))
        && let Place::Leaving(k) = std::mem::replace(&mut a.place, Place::Here)
    {
        let mut chain = pc.chain_of(k.held)?;
        drop(chain.take_checkpoint());
        a.place = Place::Host(Box::new((o.h, Held::of(chain))));
        b.s.release_copied(k.slot)?;
        a.since = Some(Instant::now());
        a.st.suspends.0 += 1;
    }
    if b.park.as_ref().is_some_and(|p| p.out.is_none()) {
        // One whose copy was given up runs on.
        for a in run.iter_mut().filter(|a| matches!(a.place, Place::Leaving(_))) {
            if let Place::Leaving(k) = std::mem::replace(&mut a.place, Place::Here) {
                a.place = Place::Aside(k);
            }
        }
    }
    r.map(|_| ())
}

/// KV-2: after a turn of `ms`: the states on their way queue copies for about the next one ([`Turns::pace`]; a round's own uploads and
/// reads share the bus with them), one at a time in each direction. With `ms` infinite all of them, at once.
fn move_along(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>, ms: f64) {
    let pace = b.turns.as_ref().map_or(0, |t| t.pace);
    let budget = if ms.is_finite() { ((ms / 8.0 * pace as f64) as usize).clamp(pace, 40 * pace) << 20 } else { usize::MAX };
    if let Err(e) = go_out(b, run, budget) {
        eprintln!("astral: a copy to the host between the turns failed ({e})");
    }
    loop {
        let next = run.iter_mut().filter(|a| matches!(a.place, Place::Coming(_))).min_by_key(|a| (a.job.class, a.id));
        let (Some(a), Some(ht)) = (next, b.park.as_mut().and_then(|p| p.host.as_mut())) else { return };
        let Place::Coming(c) = &mut a.place else { return };
        let done = if budget == usize::MAX { c.mv.flush(&mut ht.hs, &ht.back).map(|()| true) } else { c.mv.pump(&mut ht.hs, &ht.back, budget) };
        let id = a.id;
        match done.and_then(|d| if d { arrive(b, run, id).map(|()| true) } else { Ok(false) }) {
            Ok(true) if budget == usize::MAX => {}
            Ok(_) => return,
            Err(e) => return end_turns(b, rx, run, id, Err(e)),
        }
    }
}

/// KV-2: the state of request `id` is complete: it takes turns from here.
fn arrive(b: &mut Backend, run: &mut [Active], id: u64) -> Result<()> {
    let vt = index(run, id).map_or(0.0, |i| level(run, run[i].job.class));
    let Some(a) = run.iter_mut().find(|a| a.id == id) else { return Ok(()) };
    let Place::Coming(c) = &mut a.place else { return Ok(()) };
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    let h = match &c.from {
        From::Own(h) => h,
        From::Shared(tokens) => &park.pool.iter().find(|e| &e.tokens == tokens).ok_or_else(no_pool)?.h,
    };
    b.s.slot_arrived(&mut c.slot, h, &mut c.ck)?;
    let Place::Coming(c) = std::mem::replace(&mut a.place, Place::Here) else { return Ok(()) };
    let Coming { slot, mut held, ck, from, t, .. } = *c;
    if ck.is_some() {
        held.put_checkpoint(ck);
    }
    a.place = Place::Aside(Box::new(Kept { slot, held }));
    if let (Some(h), Some(ht)) = (came_from(Some(park), from), park.host.as_mut()) {
        h.release(&mut ht.hs);
    }
    a.st.split_ms.1 = t.elapsed().as_secs_f64() * 1e3;
    if let Some(t) = a.since.take() {
        a.st.suspends.1 += t.elapsed().as_secs_f64() * 1e3;
    }
    a.vt = a.vt.max(vt);
    Ok(())
}

/// KV-2: when a background request waits for room, or little is left: the parked conversation that would leave next is copied to the
/// host between the turns, so that it can leave at once. It stays usable where it is until then.
fn write_ahead(b: &mut Backend, run: &[Active]) -> Result<()> {
    let low = b.s.pool_bytes().0 < b.s.pool_need(2 * ROWS_AHEAD);
    let (Some(t), Some(park)) = (b.turns.as_mut(), b.park.as_mut()) else { return Ok(()) };
    let short = t.short.take();
    t.at_once = false;
    park.sweep()?;
    if park.out.is_some() || !(short || low) {
        return Ok(());
    }
    let Some(i) = spare_lane(park, run, Class::Background, false) else { return Ok(()) };
    let (lane, Some(ht)) = (&park.lanes[i], park.host.as_mut()) else {
        t.at_once = true;
        return Ok(());
    };
    let Tier::Slot(sl) = &lane.state else { return Ok(()) };
    match b.s.slot_to_host_later(sl, lane.chain.checkpoint(), &mut ht.hs, &ht.copy)? {
        Some((h, mv)) => park.out = Some(Leaving { what: Goes::Lane(lane.ver), h, mv }),
        None => {
            // Host memory for it is taken on another thread; when none can be, the copy is made when the room is needed.
            ht.hs.grow_ahead(lane.bytes(), true);
            t.at_once = !ht.hs.growing();
        }
    }
    Ok(())
}

/// KV-2: the running request `id`, between its turns, leaves for the host between the others' turns. False when that cannot start now.
fn leave(b: &mut Backend, run: &mut [Active], id: u64) -> Result<bool> {
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    let (Some(a), Some(ht), None) = (run.iter_mut().find(|a| a.id == id), park.host.as_mut(), &park.out) else { return Ok(false) };
    let Place::Aside(k) = &mut a.place else { return Ok(false) };
    b.s.settle_slots(&mut [&mut k.slot])?;
    let Some((h, mv)) = b.s.slot_to_host_later(&k.slot, k.held.checkpoint(), &mut ht.hs, &ht.copy)? else {
        ht.hs.grow_ahead(k.slot.bytes(), true);
        return Ok(false);
    };
    park.out = Some(Leaving { what: Goes::Run(id), h, mv });
    if let Place::Aside(k) = std::mem::replace(&mut a.place, Place::Here) {
        a.place = Place::Leaving(k);
    }
    Ok(true)
}

/// KV-2: the session's rows below `rows` mapped while there are still enough for many rounds: from what is free or leaves without a copy;
/// else copies start, a running background request's when no parked conversation is left to go.
fn grow_early(b: &mut Backend, run: &mut [Active], id: u64, rows: usize, class: Class) -> Result<()> {
    while !b.s.reserve_rows(rows)? {
        let park = b.park.as_mut().ok_or_else(no_pool)?;
        if let Some(i) = spare_lane(park, run, class, true) {
            park.demote(&b.s, i)?;
            continue;
        }
        let (busy, lanes) = (park.out.is_some(), spare_lane(park, run, class, false).is_some());
        if let Some(t) = b.turns.as_ref() {
            t.short.set(true);
        }
        let newest = run.iter().filter(|a| a.id != id && a.job.class == Class::Background && matches!(a.place, Place::Aside(_))).map(|a| a.id).max();
        if let Some(n) = newest.filter(|_| !busy && !lanes) {
            leave(b, run, n)?;
        }
        return Ok(());
    }
    Ok(())
}

/// KV-2: the longest waiting request on the host (interactive ones first) back on the device once it has room to go on, or, when no
/// other is on the device, whatever has to leave for it.
fn back_from_host(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>) {
    while let Some((class, id, pos)) = run
        .iter()
        .filter_map(|a| match &a.place {
            // In its prefill it needs the rows of its whole prompt.
            Place::Host(p) => Some((a.job.class, a.id, (p.0.pos() as usize).max(a.job.prompt.len()))),
            _ => None,
        })
        .min()
    {
        let alone = run.iter().all(|a| matches!(a.place, Place::Host(_)));
        if !alone && !enough(b, run, class, b.s.pool_need(pos + 2 * ROWS_AHEAD), &[]) {
            return;
        }
        if let Err(e) = resume(b, run, id) {
            end_turns(b, rx, run, id, Err(e));
        }
    }
}

/// KV-2: the request `id`, on the host, gets a state again; its copies run between the others' turns.
fn resume(b: &mut Backend, run: &mut [Active], id: u64) -> Result<()> {
    let Some(a) = run.iter().find(|a| a.id == id) else { return Ok(()) };
    let Place::Host(p) = &a.place else { return Ok(()) };
    // In its prefill it needs the rows of its whole prompt.
    let (class, rows) = (a.job.class, (p.0.pos() as usize).max(a.job.prompt.len()) + ROWS_AHEAD);
    let mut slot = make_slot(b, run, rows, class)?;
    if slot.is_none() && !run.iter().any(|a| matches!(a.place, Place::Here)) {
        // The conversation that just ended still holds the session's state: it goes rather than this one waits for ever.
        b.pc.as_mut().ok_or_else(no_pool)?.forget();
        b.s.reset()?;
        slot = make_slot(b, run, rows, class)?;
    }
    let slot = slot.ok_or_else(no_room)?;
    let Some(a) = run.iter_mut().find(|a| a.id == id) else { return Ok(()) };
    let Place::Host(p) = &a.place else { return Ok(()) };
    let r = b.s.slot_from_host_later(&slot, &p.0).and_then(|r| r.ok_or_else(no_room));
    let (mv, ck) = match r {
        Ok(x) => x,
        Err(e) => {
            b.s.release_state(slot)?;
            return Err(e);
        }
    };
    if let Place::Host(p) = std::mem::replace(&mut a.place, Place::Here) {
        let (h, held) = *p;
        a.place = Place::Coming(Box::new(Coming { slot, held, ck, from: From::Own(h), mv, t: Instant::now() }));
    }
    Ok(())
}

/// KV-2: one launch or one round of the request whose turn it is; its milliseconds.
fn take_turn(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>) -> f64 {
    let tmax = b.s.tmax();
    let (ids, t): (Vec<u64>, Vec<Turn>) = run
        .iter()
        .filter(|a| runs(a))
        .map(|a| {
            let prefill = match &a.ph {
                Phase::Prefill(p) => Some((p.left(a.job.prompt.len(), tmax), a.job.queued.elapsed())),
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
    let short = |a: &&&Active| at(a).is_some_and(|(p, r)| r < (p + ROWS_ROUND).min(cap) || (r < (p + ROWS_AHEAD / 2).min(cap) && a.st.rounds % 64 == 0));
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
            (d.t, d.fin) = force_close(&mut b.s, &a.job, &mut a.st, last, d.sp.as_ref())?;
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
            Some(sp) => judge_found(s, st, sp, found.as_deref().map(|f| &f[at..at + t]), at, &Round { step: &p.step, dist: &p.dist, c0: p.c0 })?,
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
fn force_close(s: &mut Session, job: &Job, st: &mut Stats, t: u32, sp: Option<&Sampling>) -> Result<(u32, Option<&'static str>)> {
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
    let stop = || job.cancel.load(Ordering::Relaxed);
    let next = match sp {
        None => match s.prefill_greedy_until_marked(&seq, &[], stop, |_: &mut Session, _: usize| Ok(()))? {
            Some(x) => x,
            None => return Ok((t, Some("cancelled"))),
        },
        Some(sp) => match s.prefill_until_marked(&seq, &[], stop, |_: &mut Session, _: usize| Ok(()))? {
            Some(l) => {
                let (w, mass) = sp.dist(host_cands(&l, sp.span()));
                pick(&w, unit(sp.seed, s.committed()) * mass)
            }
            None => return Ok((t, Some("cancelled"))),
        },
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
    /// The prompt tokens the state held at the start, and the launches asked for since.
    first: usize,
    launches: usize,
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
            Some(p) => job.anchors.iter().copied().filter(|&a| a >= p.pool_min && a < job.prompt.len()).collect(),
            None => Vec::new(),
        };
        Prefill { first: start, launches: 0, anchors, next: 0, start, run: None, rest: false, endp: None, t0: Instant::now() }
    }

    /// The prompt tokens left to prefill, as counted for the scheduler (launches of `tmax`).
    fn left(&self, prompt: usize, tmax: usize) -> usize {
        prompt.saturating_sub(self.first + self.launches * tmax)
    }

    fn plan(&mut self, s: &Session, pc: &Option<PrefixCache>, job: &Job) -> Result<PrefillRun> {
        while self.anchors.get(self.next).is_some_and(|&a| a <= self.start) {
            self.next += 1;
        }
        if let Some(&a) = self.anchors.get(self.next) {
            return s.prefill_start(&job.prompt[self.start..a], &[]);
        }
        self.rest = true;
        // Q4-21 (ASTRAL_Q4_REUSE_CK): a host checkpoint at each mark point, taken between the prefill's launches.
        // Q4-21 (ASTRAL_Q4_REUSE_END): and at the prefill's end point when it is not a grid point.
        let (start, len) = (self.start, job.prompt.len());
        let grid: Vec<usize> = pc.as_ref().map(|pc| pc.mark_points(start, len)).unwrap_or_default();
        self.endp = pc.as_ref().and_then(|pc| pc.end_point(start, len)).filter(|p| !grid.contains(p));
        let mut marks: Vec<usize> = grid.iter().copied().chain(self.endp).map(|m| m - start).collect();
        marks.sort_unstable();
        s.prefill_start(&job.prompt[start..], &marks)
    }

    fn launch(&mut self, s: &mut Session, pc: &mut Option<PrefixCache>, park: &mut Option<Park>, job: &Job, st: &mut Stats, gate: &dyn Fn(&Job, usize) -> bool) -> Result<Launched> {
        let mut run = match self.run.take() {
            Some(r) => r,
            None => self.plan(s, pc, job)?,
        };
        // Before each prefill launch: a cancel, or (Q4-25) the job giving way, with the prompt tokens left.
        let left = self.left(job.prompt.len(), s.tmax());
        if job.cancel.load(Ordering::Relaxed) || {
            self.launches += 1;
            gate(job, left)
        } {
            s.drop_staged();
            return Ok(Launched::Stopped);
        }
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

/// Module-private backend for [`Decode`], allowing static dispatch over [`SessionDecode`] in production and a mock in unit tests.
trait DecodeBackend {
    fn has_draft(&self) -> bool;
    fn committed(&self) -> u64;
    fn capacity(&self) -> u32;
    fn round_room(&mut self) -> Result<()>;
    fn after_prefill(&mut self, prompt: &[u32], sampled: bool) -> Result<(u32, Vec<f32>)>;
    fn propose(&mut self, anchor: u32, draw: Option<Draw>) -> Result<Guess>;
    fn verify_greedy(&mut self, step: &[u32]) -> Result<Vec<u32>>;
    fn verify_sampled(&mut self, st: &mut Stats, sp: &Sampling, r: &Round<'_>) -> Result<(usize, u32)>;
    fn step_greedy(&mut self, t: u32) -> Result<u32>;
    fn step_sampled(&mut self, st: &mut Stats, sp: &Sampling, t: u32) -> Result<u32>;
    fn commit(&mut self, kept: usize) -> Result<()>;
    fn force_close(&mut self, job: &Job, st: &mut Stats, t: u32, sp: Option<&Sampling>) -> Result<(u32, Option<&'static str>)>;
}

/// Thin zero-allocation [`DecodeBackend`] adapter over a live [`Session`], [`PrefixCache`], [`Park`], and `gpu_sample`.
struct SessionDecode<'a> {
    s: &'a mut Session,
    pc: &'a mut Option<PrefixCache>,
    park: &'a mut Option<Park>,
    gpu_sample: bool,
}

impl DecodeBackend for SessionDecode<'_> {
    fn has_draft(&self) -> bool {
        self.s.draft().is_some()
    }

    fn committed(&self) -> u64 {
        self.s.committed()
    }

    fn capacity(&self) -> u32 {
        self.s.capacity
    }

    fn round_room(&mut self) -> Result<()> {
        round_room(self.park, self.s)
    }

    fn after_prefill(&mut self, prompt: &[u32], sampled: bool) -> Result<(u32, Vec<f32>)> {
        let res = if sampled { (0, self.s.logits_row(0)?) } else { (self.s.greedy_last()?, Vec::new()) };
        if let Some(pc) = self.pc.as_mut() {
            pc.prefilled(self.s, prompt)?;
        }
        Ok(res)
    }

    fn propose(&mut self, anchor: u32, draw: Option<Draw>) -> Result<Guess> {
        match draw {
            Some(d) => self.s.propose_drawn(anchor, d),
            None => Ok(Guess { ids: self.s.propose(anchor, None)?, ..Guess::default() }),
        }
    }

    fn verify_greedy(&mut self, step: &[u32]) -> Result<Vec<u32>> {
        self.s.verify_greedy(step)
    }

    fn verify_sampled(&mut self, st: &mut Stats, sp: &Sampling, r: &Round<'_>) -> Result<(usize, u32)> {
        judge_rows(self.s, st, sp, self.gpu_sample, r)
    }

    fn step_greedy(&mut self, t: u32) -> Result<u32> {
        self.s.step_greedy(t)
    }

    fn step_sampled(&mut self, st: &mut Stats, sp: &Sampling, t: u32) -> Result<u32> {
        sampled_step(self.s, st, sp, self.gpu_sample, t)
    }

    fn commit(&mut self, kept: usize) -> Result<()> {
        self.s.commit(kept)?;
        Ok(())
    }

    fn force_close(&mut self, job: &Job, st: &mut Stats, t: u32, sp: Option<&Sampling>) -> Result<(u32, Option<&'static str>)> {
        force_close(self.s, job, st, t, sp)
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
    fn start<B: DecodeBackend>(b: &mut B, job: &Job, st: &mut Stats, k: Knobs, t0: Instant) -> Result<Self> {
        let sp = job.sampling.map(|(temp, top_p, seed)| Sampling { temp, top_p, top_k: job.top_k, seed });
        let (greedy, row) = b.after_prefill(&job.prompt, sp.is_some())?;
        st.prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        let td = Instant::now();
        let mut t = match &sp {
            None => greedy,
            Some(sp) => {
                let (w, mass) = sp.dist(host_cands(&row, sp.span()));
                pick(&w, unit(sp.seed, b.committed()) * mass)
            }
        };
        let mut fin = emit(job, st, t);
        if fin == Some("budget") {
            (t, fin) = b.force_close(job, st, t, sp.as_ref())?;
        }
        let spec = job.use_draft && b.has_draft() && (sp.is_none() || k.spec_sample);
        st.mode = match (sp.is_some(), spec) {
            (true, true) => "spec-sampled",
            (true, false) => "plain-sampled",
            (false, true) => "spec",
            (false, false) => "plain",
        };
        let limit = (job.prompt.len() + job.max_tokens).min(b.capacity() as usize);
        let lk = k.lookup.filter(|_| spec).map(|(n, min)| Lookup::new(n, min, (k.block - 1) as usize, &job.prompt, limit));
        let lead = if spec && sp.is_some() { k.spec_lead } else { 0 };
        Ok(Decode { t, fin, sp, spec, lead, lk, td })
    }

    fn round<B: DecodeBackend>(&mut self, b: &mut B, job: &Job, st: &mut Stats, k: Knobs) -> Result<()> {
        b.round_room()?;
        let spec = self.spec && self.lead == 0;
        if b.committed() + if spec { k.block } else { 1 } > u64::from(b.capacity()) {
            self.fin = Some("length");
            return Ok(());
        }
        if spec {
            return self.spec_round(b, job, st, k);
        }
        self.lead = self.lead.saturating_sub(1);
        self.t = match &self.sp {
            Some(sp) => b.step_sampled(st, sp, self.t)?,
            None => b.step_greedy(self.t)?,
        };
        self.fin = emit(job, st, self.t);
        if self.fin == Some("budget") {
            (self.t, self.fin) = b.force_close(job, st, self.t, self.sp.as_ref())?;
        }
        Ok(())
    }

    fn spec_round<B: DecodeBackend>(&mut self, b: &mut B, job: &Job, st: &mut Stats, k: Knobs) -> Result<()> {
        let c0 = b.committed();
        let tp = st.round_log.is_some().then(Instant::now);
        let hit = self.lk.as_mut().and_then(|l| l.propose(&st.tokens));
        let looked = hit.is_some();
        let Guess { ids: drafts, dist, .. } = match (hit, k.draft_temp.zip(self.sp.as_ref())) {
            (Some(ids), _) => Guess { ids, ..Guess::default() },
            (None, Some((r, sp))) => b.propose(self.t, Some(sp.draw(r, c0)))?,
            (None, None) => b.propose(self.t, None)?,
        };
        let tv = tp.map(|_| Instant::now());
        let mut step = Vec::with_capacity(drafts.len() + 1);
        step.push(self.t);
        step.extend_from_slice(&drafts);
        let (acc, next) = match &self.sp {
            None => {
                let choice = b.verify_greedy(&step)?;
                let acc = drafts.iter().zip(&choice).take_while(|(d, c)| d == c).count();
                (acc, choice[acc])
            }
            Some(sp) => b.verify_sampled(st, sp, &Round { step: &step, dist: &dist, c0 })?,
        };
        self.t = next;
        let kept = emit_round(job, st, &drafts[..acc], next, &mut self.fin);
        b.commit(kept)?;
        let spent = (self.fin == Some("budget")).then(|| if kept < acc { drafts[kept] } else { next });
        st.rounds += 1;
        st.accepted += acc;
        log_round(st, c0, drafts, acc, kept, looked, tp, tv);
        if let Some(last) = spent {
            (self.t, self.fin) = b.force_close(job, st, last, self.sp.as_ref())?;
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
fn judge_rows(s: &mut Session, st: &mut Stats, sp: &Sampling, gpu: bool, r: &Round<'_>) -> Result<(usize, u32)> {
    if gpu {
        s.expect_cands(sp.span(), sp.top_k as usize);
    }
    let rows = s.verify_rows(r.step)?;
    let found = if gpu { Some(s.cand_rows(rows, sp.span(), sp.top_k as usize)?) } else { None };
    judge_found(s, st, sp, found.as_deref(), 0, r)
}

/// [`judge_rows`] on the last verify's rows from `at` on, whose candidates are `found` (within the request's span or a wider one).
fn judge_found(s: &Session, st: &mut Stats, sp: &Sampling, found: Option<&[Cands]>, at: usize, r: &Round<'_>) -> Result<(usize, u32)> {
    let Round { step, dist, c0 } = *r;
    let (span, drafts) = (sp.span(), &step[1..]);
    let mut acc = 0;
    for i in 0..step.len() {
        let row = match found {
            Some(f) => match &f[i] {
                (m, Some(c)) => (*m, c.iter().copied().filter(|p| p.1 >= *m - span).collect()),
                (_, None) => {
                    st.sample_full_rows += 1;
                    host_cands(&s.logits_row(at + i)?, span)
                }
            },
            None => host_cands(&s.logits_row(at + i)?, span),
        };
        let (w, mass) = sp.dist(row);
        let pos = c0 + i as u64 + 1;
        match drafts.get(i) {
            Some(&d) => match dist.get(i).map_or_else(|| judge(&w, mass, d, sp.seed, pos), |q| judge_drawn(&w, mass, d, q, sp.seed, pos)) {
                None => acc += 1,
                Some(x) => return Ok((acc, x)),
            },
            None => return Ok((acc, pick(&w, unit(sp.seed, pos) * mass))),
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
    /// prefix whose weight reaches top_p of theirs; (id, weight) and the weights' sum.
    fn dist(&self, (max, mut c): (f32, Vec<(u32, f32)>)) -> (Vec<(u32, f64)>, f64) {
        let by = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let k = self.top_k as usize;
        if k > 0 && k < c.len() {
            // The order is total, so the first k are the same as a full sort's.
            c.select_nth_unstable_by(k, by);
            c.truncate(k);
        }
        c.sort_unstable_by(by);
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

/// A row's candidates from the device: its largest finite logit, and the (index, logit) pairs (None: too many).
type Cands = (f32, Option<Vec<(u32, f32)>>);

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
    use super::{
        block_rows, emit_round, first_out, first_to_go, host_cands, judge, judge_drawn, log_round, longest_prefix, oldest, pick, round_log_json, share_rows, unit, Class, CopyState, Lookup, Sampling,
        Stats, Turn, Turns, PARK_STALE,
    };
    use crate::engine::{Event, Job};
    use std::cell::Cell;
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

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

    #[derive(Debug, PartialEq, Eq)]
    enum MockOp {
        AfterPrefill { sampled: bool },
        RoundRoom,
        Committed(u64),
        Propose { anchor: u32, drawn: bool },
        VerifyGreedy(Vec<u32>),
        VerifySampled { step: Vec<u32>, c0: u64, has_dist: bool },
        StepGreedy(u32),
        StepSampled(u32),
        Commit(usize),
        ForceClose { t: u32, sampled: bool },
    }

    struct MockDecodeBackend {
        has_draft: bool,
        committed: u64,
        capacity: u32,
        first_greedy: u32,
        first_logits: Vec<f32>,
        steps_greedy: std::collections::VecDeque<u32>,
        steps_sampled: std::collections::VecDeque<u32>,
        proposals: std::collections::VecDeque<super::Guess>,
        verifies_greedy: std::collections::VecDeque<Vec<u32>>,
        verifies_sampled: std::collections::VecDeque<(usize, u32)>,
        force_close_next: std::collections::VecDeque<u32>,
        ops: std::cell::RefCell<Vec<MockOp>>,
    }

    impl MockDecodeBackend {
        fn new(committed: u64, capacity: u32) -> Self {
            Self {
                has_draft: false,
                committed,
                capacity,
                first_greedy: 0,
                first_logits: Vec::new(),
                steps_greedy: Default::default(),
                steps_sampled: Default::default(),
                proposals: Default::default(),
                verifies_greedy: Default::default(),
                verifies_sampled: Default::default(),
                force_close_next: Default::default(),
                ops: Default::default(),
            }
        }
    }

    impl super::DecodeBackend for MockDecodeBackend {
        fn has_draft(&self) -> bool {
            self.has_draft
        }

        fn committed(&self) -> u64 {
            self.ops.borrow_mut().push(MockOp::Committed(self.committed));
            self.committed
        }

        fn capacity(&self) -> u32 {
            self.capacity
        }

        fn round_room(&mut self) -> astral_core::Result<()> {
            self.ops.borrow_mut().push(MockOp::RoundRoom);
            Ok(())
        }

        fn after_prefill(&mut self, _prompt: &[u32], sampled: bool) -> astral_core::Result<(u32, Vec<f32>)> {
            self.ops.borrow_mut().push(MockOp::AfterPrefill { sampled });
            if sampled {
                Ok((0, self.first_logits.clone()))
            } else {
                Ok((self.first_greedy, Vec::new()))
            }
        }

        fn propose(&mut self, anchor: u32, draw: Option<super::Draw>) -> astral_core::Result<super::Guess> {
            self.ops.borrow_mut().push(MockOp::Propose { anchor, drawn: draw.is_some() });
            Ok(self.proposals.pop_front().expect("mock proposal"))
        }

        fn verify_greedy(&mut self, step: &[u32]) -> astral_core::Result<Vec<u32>> {
            self.ops.borrow_mut().push(MockOp::VerifyGreedy(step.to_vec()));
            Ok(self.verifies_greedy.pop_front().expect("mock verify_greedy"))
        }

        fn verify_sampled(&mut self, _st: &mut Stats, _sp: &Sampling, r: &super::Round<'_>) -> astral_core::Result<(usize, u32)> {
            self.ops.borrow_mut().push(MockOp::VerifySampled { step: r.step.to_vec(), c0: r.c0, has_dist: !r.dist.is_empty() });
            Ok(self.verifies_sampled.pop_front().expect("mock verify_sampled"))
        }

        fn step_greedy(&mut self, t: u32) -> astral_core::Result<u32> {
            self.ops.borrow_mut().push(MockOp::StepGreedy(t));
            self.committed += 1;
            Ok(self.steps_greedy.pop_front().expect("mock step_greedy"))
        }

        fn step_sampled(&mut self, _st: &mut Stats, _sp: &Sampling, t: u32) -> astral_core::Result<u32> {
            self.ops.borrow_mut().push(MockOp::StepSampled(t));
            self.committed += 1;
            Ok(self.steps_sampled.pop_front().expect("mock step_sampled"))
        }

        fn commit(&mut self, kept: usize) -> astral_core::Result<()> {
            self.ops.borrow_mut().push(MockOp::Commit(kept));
            self.committed += 1 + kept as u64;
            Ok(())
        }

        fn force_close(&mut self, job: &Job, st: &mut Stats, t: u32, sp: Option<&Sampling>) -> astral_core::Result<(u32, Option<&'static str>)> {
            self.ops.borrow_mut().push(MockOp::ForceClose { t, sampled: sp.is_some() });
            let Some(b) = job.think.as_ref() else { return Ok((t, None)) };
            st.think_left = None;
            st.think_forced = true;
            if self.committed + 1 + b.end.len() as u64 > u64::from(self.capacity) {
                return Ok((t, Some("length")));
            }
            for &x in &b.end {
                if let Some(f) = super::emit(job, st, x) {
                    return Ok((x, Some(f)));
                }
            }
            self.committed += 1 + b.end.len() as u64;
            let next = self.force_close_next.pop_front().expect("mock force_close_next");
            let fin = super::emit(job, st, next);
            Ok((next, fin))
        }
    }

    fn run_decode(b: &mut MockDecodeBackend, job: &Job, st: &mut Stats, k: super::Knobs) -> &'static str {
        let mut d = super::Decode::start(b, job, st, k, std::time::Instant::now()).unwrap();
        while d.fin.is_none() {
            d.round(b, job, st, k).unwrap();
        }
        d.fin.unwrap()
    }

    fn make_job(
        prompt: Vec<u32>,
        max_tokens: usize,
        stop_ids: Vec<u32>,
        use_draft: bool,
        sampling: Option<(f32, f32, u64)>,
        think: Option<crate::engine::ThinkBudget>,
    ) -> (Job, mpsc::Receiver<Event>) {
        let (tx, rx) = mpsc::channel();
        let mut job = Job::new_for_test(prompt);
        job.tx = tx;
        job.max_tokens = max_tokens;
        job.stop_ids = stop_ids;
        job.use_draft = use_draft;
        job.sampling = sampling;
        job.think = think;
        (job, rx)
    }

    fn sent_tokens(rx: mpsc::Receiver<Event>) -> Vec<u32> {
        rx.iter().filter_map(|e| if let Event::Token(t) = e { Some(t) } else { None }).collect()
    }

    fn peaked_logits(vocab: usize, best: usize) -> Vec<f32> {
        let mut l = vec![-100.0f32; vocab];
        l[best] = 10.0;
        l
    }

    #[test]
    fn decode_plain_greedy_and_sampled_modes_and_spec_sample_guard() {
        // Greedy without draft -> "plain", stops at stop_id 99.
        let (job, rx) = make_job(vec![1, 2], 10, vec![99], true, None, None);
        let mut b = MockDecodeBackend::new(2, 64);
        b.first_greedy = 10;
        b.steps_greedy = [11, 99].into();
        let mut st = Stats::default();
        let k = super::Knobs { block: 4, spec_sample: true, spec_lead: 0, draft_temp: None, lookup: None };
        let fin = run_decode(&mut b, &job, &mut st, k);
        drop(job);
        assert_eq!(fin, "stop");
        assert_eq!(st.mode, "plain");
        assert_eq!(st.tokens, [10, 11]);
        assert_eq!(sent_tokens(rx), [10, 11]);
        assert_eq!(
            *b.ops.borrow(),
            [MockOp::AfterPrefill { sampled: false }, MockOp::RoundRoom, MockOp::Committed(2), MockOp::StepGreedy(10), MockOp::RoundRoom, MockOp::Committed(3), MockOp::StepGreedy(11),]
        );

        // Sampled with draft present but spec_sample = false -> "plain-sampled".
        let (job, rx) = make_job(vec![1, 2], 3, vec![99], true, Some((1.0, 1.0, 42)), None);
        let mut b = MockDecodeBackend::new(2, 64);
        b.has_draft = true;
        b.first_logits = peaked_logits(32, 7);
        b.steps_sampled = [8, 9].into();
        let mut st = Stats::default();
        let k = super::Knobs { block: 4, spec_sample: false, spec_lead: 2, draft_temp: None, lookup: None };
        let fin = run_decode(&mut b, &job, &mut st, k);
        drop(job);
        assert_eq!(fin, "length");
        assert_eq!(st.mode, "plain-sampled");
        assert_eq!(st.tokens, [7, 8, 9]);
        assert_eq!(sent_tokens(rx), [7, 8, 9]);
        assert!(!b.ops.borrow().iter().any(|op| matches!(op, MockOp::Propose { .. })));

        // Greedy with draft present but use_draft = false -> "plain".
        let (job, _rx) = make_job(vec![1, 2], 2, vec![99], false, None, None);
        let mut b = MockDecodeBackend::new(2, 64);
        b.has_draft = true;
        b.first_greedy = 5;
        b.steps_greedy = [6].into();
        let mut st = Stats::default();
        assert_eq!(run_decode(&mut b, &job, &mut st, k), "length");
        assert_eq!(st.mode, "plain");
        assert_eq!(st.tokens, [5, 6]);
    }

    #[test]
    fn decode_speculative_greedy_order_telemetry_and_stop() {
        let (job, rx) = make_job(vec![1, 2], 20, vec![99], true, None, None);
        let mut b = MockDecodeBackend::new(2, 64);
        b.has_draft = true;
        b.first_greedy = 10;
        b.proposals = [super::Guess { ids: vec![11, 12], ..Default::default() }, super::Guess { ids: vec![14, 99, 15], ..Default::default() }].into();
        b.verifies_greedy = [vec![11, 12, 13], vec![14, 99, 15, 16]].into();
        let mut st = Stats { round_log: Some(Vec::new()), ..Stats::default() };
        let k = super::Knobs { block: 4, spec_sample: false, spec_lead: 3, draft_temp: None, lookup: None };
        let fin = run_decode(&mut b, &job, &mut st, k);
        drop(job);
        assert_eq!(fin, "stop");
        assert_eq!(st.mode, "spec");
        assert_eq!(st.rounds, 2);
        assert_eq!(st.accepted, 5);
        assert_eq!(st.tokens, [10, 11, 12, 13, 14]);
        assert_eq!(sent_tokens(rx), [10, 11, 12, 13, 14]);
        let log = st.round_log.as_deref().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!((log[0].c0, log[0].acc, log[0].kept, log[0].lookup), (2, 2, 2, false));
        assert_eq!((log[1].c0, log[1].acc, log[1].kept, log[1].lookup), (5, 3, 1, false));
        // Exact side-effect order: greedy ignores spec_lead, reads committed before propose, and commits after verify.
        assert_eq!(
            *b.ops.borrow(),
            [
                MockOp::AfterPrefill { sampled: false },
                MockOp::RoundRoom,
                MockOp::Committed(2),
                MockOp::Committed(2),
                MockOp::Propose { anchor: 10, drawn: false },
                MockOp::VerifyGreedy(vec![10, 11, 12]),
                MockOp::Commit(2),
                MockOp::RoundRoom,
                MockOp::Committed(5),
                MockOp::Committed(5),
                MockOp::Propose { anchor: 13, drawn: false },
                MockOp::VerifyGreedy(vec![13, 14, 99, 15]),
                MockOp::Commit(1),
            ]
        );
    }

    #[test]
    fn decode_speculative_sampled_spec_lead_warmup_and_draft_temp() {
        let (job, rx) = make_job(vec![1, 2], 10, vec![99], true, Some((0.8, 0.95, 7)), None);
        let mut b = MockDecodeBackend::new(2, 64);
        b.has_draft = true;
        b.first_logits = peaked_logits(32, 10);
        b.steps_sampled = [11, 12].into();
        b.proposals = [super::Guess { ids: vec![13, 14], dist: vec![vec![(13, 0.9)], vec![(14, 0.8)]], ..Default::default() }].into();
        b.verifies_sampled = [(1, 99)].into();
        let mut st = Stats::default();
        let k = super::Knobs { block: 4, spec_sample: true, spec_lead: 2, draft_temp: Some(0.5), lookup: None };
        let fin = run_decode(&mut b, &job, &mut st, k);
        drop(job);
        assert_eq!(fin, "stop");
        assert_eq!(st.mode, "spec-sampled");
        assert_eq!(st.rounds, 1);
        assert_eq!(st.accepted, 1);
        assert_eq!(st.tokens, [10, 11, 12, 13]);
        assert_eq!(sent_tokens(rx), [10, 11, 12, 13]);
        assert_eq!(
            *b.ops.borrow(),
            [
                MockOp::AfterPrefill { sampled: true },
                MockOp::Committed(2),
                MockOp::RoundRoom,
                MockOp::Committed(2),
                MockOp::StepSampled(10),
                MockOp::RoundRoom,
                MockOp::Committed(3),
                MockOp::StepSampled(11),
                MockOp::RoundRoom,
                MockOp::Committed(4),
                MockOp::Committed(4),
                MockOp::Propose { anchor: 12, drawn: true },
                MockOp::VerifySampled { step: vec![12, 13, 14], c0: 4, has_dist: true },
                MockOp::Commit(1),
            ]
        );
    }

    #[test]
    fn decode_capacity_limits_plain_and_speculative() {
        // Plain mode: committed 9, capacity 10 -> 1 step runs, next round hits committed + 1 > 10.
        let (job, _rx) = make_job(vec![1; 9], 10, vec![99], false, None, None);
        let mut b = MockDecodeBackend::new(9, 10);
        b.first_greedy = 20;
        b.steps_greedy = [21].into();
        let mut st = Stats::default();
        let k = super::Knobs { block: 4, spec_sample: false, spec_lead: 0, draft_temp: None, lookup: None };
        assert_eq!(run_decode(&mut b, &job, &mut st, k), "length");
        assert_eq!(st.tokens, [20, 21]);
        assert_eq!(*b.ops.borrow(), [MockOp::AfterPrefill { sampled: false }, MockOp::RoundRoom, MockOp::Committed(9), MockOp::StepGreedy(20), MockOp::RoundRoom, MockOp::Committed(10),]);

        // Speculative mode: committed 7, block 4, capacity 10 -> 7 + 4 > 10 ends before propose.
        let (job, _rx) = make_job(vec![1; 7], 10, vec![99], true, None, None);
        let mut b = MockDecodeBackend::new(7, 10);
        b.has_draft = true;
        b.first_greedy = 20;
        let mut st = Stats::default();
        assert_eq!(run_decode(&mut b, &job, &mut st, k), "length");
        assert_eq!(st.tokens, [20]);
        assert_eq!(st.rounds, 0);
        assert_eq!(*b.ops.borrow(), [MockOp::AfterPrefill { sampled: false }, MockOp::RoundRoom, MockOp::Committed(7)]);
    }

    #[test]
    fn decode_lookup_hit_bypasses_draft_propose_and_records_telemetry() {
        // Prompt [1, 2, 3, 4, 1] + first token 2 -> tail [1, 2] matches at 0 and proposes [3, 4, 1].
        let (job, rx) = make_job(vec![1, 2, 3, 4, 1], 10, vec![99], true, None, None);
        let mut b = MockDecodeBackend::new(5, 64);
        b.has_draft = true;
        b.first_greedy = 2;
        b.verifies_greedy = [vec![3, 4, 99, 5]].into();
        let mut st = Stats { round_log: Some(Vec::new()), ..Stats::default() };
        let k = super::Knobs { block: 4, spec_sample: false, spec_lead: 0, draft_temp: None, lookup: Some((2, 1)) };
        let fin = run_decode(&mut b, &job, &mut st, k);
        drop(job);
        assert_eq!(fin, "stop");
        assert_eq!(st.tokens, [2, 3, 4]);
        assert_eq!(sent_tokens(rx), [2, 3, 4]);
        assert_eq!((st.lookups, st.lookup_accepted), (1, 2));
        assert!(st.round_log.as_deref().unwrap()[0].lookup);
        assert!(!b.ops.borrow().iter().any(|op| matches!(op, MockOp::Propose { .. })));
        assert_eq!(
            *b.ops.borrow(),
            [MockOp::AfterPrefill { sampled: false }, MockOp::RoundRoom, MockOp::Committed(5), MockOp::Committed(5), MockOp::VerifyGreedy(vec![2, 3, 4, 1]), MockOp::Commit(2)]
        );
    }

    #[test]
    fn decode_force_close_transitions_in_start_plain_and_spec_rounds() {
        let think = |budget: usize| Some(crate::engine::ThinkBudget { budget, close: 77, end: vec![76, 77] });
        let k = super::Knobs { block: 4, spec_sample: true, spec_lead: 0, draft_temp: None, lookup: None };

        // 1. Triggered on first token in Decode::start (greedy), then continues plain decode to stop.
        let (job, rx) = make_job(vec![1, 2], 20, vec![99], false, None, think(1));
        let mut b = MockDecodeBackend::new(2, 64);
        b.first_greedy = 10;
        b.force_close_next = [50].into();
        b.steps_greedy = [99].into();
        let mut st = Stats { think_left: Some(1), ..Stats::default() };
        let fin = run_decode(&mut b, &job, &mut st, k);
        drop(job);
        assert_eq!(fin, "stop");
        assert!(st.think_forced && st.think_left.is_none());
        assert_eq!(sent_tokens(rx), [10, 76, 77, 50]);
        assert_eq!(*b.ops.borrow(), [MockOp::AfterPrefill { sampled: false }, MockOp::ForceClose { t: 10, sampled: false }, MockOp::RoundRoom, MockOp::Committed(5), MockOp::StepGreedy(50)]);

        // 2. Triggered on first token in Decode::start (sampled).
        let (job, rx) = make_job(vec![1, 2], 20, vec![99], false, Some((1.0, 1.0, 5)), think(1));
        let mut b = MockDecodeBackend::new(2, 64);
        b.first_logits = peaked_logits(32, 10);
        b.force_close_next = [99].into();
        let mut st = Stats { think_left: Some(1), ..Stats::default() };
        let fin = run_decode(&mut b, &job, &mut st, k);
        drop(job);
        assert_eq!(fin, "stop");
        assert!(st.think_forced);
        assert_eq!(sent_tokens(rx), [10, 76, 77]);
        assert_eq!(*b.ops.borrow(), [MockOp::AfterPrefill { sampled: true }, MockOp::Committed(2), MockOp::ForceClose { t: 10, sampled: true }]);

        // 3. Triggered during a plain warmup step in Decode::round (sampled).
        let (job, rx) = make_job(vec![1, 2], 20, vec![99], true, Some((1.0, 1.0, 5)), think(2));
        let mut b = MockDecodeBackend::new(2, 64);
        b.has_draft = true;
        b.first_logits = peaked_logits(32, 10);
        b.steps_sampled = [11].into();
        b.force_close_next = [99].into();
        let mut st = Stats { think_left: Some(2), ..Stats::default() };
        let kw = super::Knobs { spec_lead: 2, ..k };
        let fin = run_decode(&mut b, &job, &mut st, kw);
        drop(job);
        assert_eq!(fin, "stop");
        assert!(st.think_forced);
        assert_eq!(sent_tokens(rx), [10, 11, 76, 77]);
        assert_eq!(
            *b.ops.borrow(),
            [MockOp::AfterPrefill { sampled: true }, MockOp::Committed(2), MockOp::RoundRoom, MockOp::Committed(2), MockOp::StepSampled(10), MockOp::ForceClose { t: 11, sampled: true },]
        );

        // 4. Triggered mid-draft in Decode::spec_round (kept < acc): commit(1) runs before force_close(drafts[1] == 21).
        let (job, rx) = make_job(vec![1, 2], 20, vec![99], true, None, think(3));
        let mut b = MockDecodeBackend::new(2, 64);
        b.has_draft = true;
        b.first_greedy = 10;
        b.proposals = [super::Guess { ids: vec![20, 21, 22], ..Default::default() }, super::Guess { ids: vec![61], ..Default::default() }].into();
        b.verifies_greedy = [vec![20, 21, 22, 23], vec![99, 62]].into();
        b.force_close_next = [60].into();
        let mut st = Stats { think_left: Some(3), ..Stats::default() };
        let fin = run_decode(&mut b, &job, &mut st, k);
        drop(job);
        assert_eq!(fin, "stop");
        assert!(st.think_forced && st.think_left.is_none());
        assert_eq!(sent_tokens(rx), [10, 20, 21, 76, 77, 60]);
        assert_eq!(
            *b.ops.borrow(),
            [
                MockOp::AfterPrefill { sampled: false },
                MockOp::RoundRoom,
                MockOp::Committed(2),
                MockOp::Committed(2),
                MockOp::Propose { anchor: 10, drawn: false },
                MockOp::VerifyGreedy(vec![10, 20, 21, 22]),
                MockOp::Commit(1),
                MockOp::ForceClose { t: 21, sampled: false },
                MockOp::RoundRoom,
                MockOp::Committed(7),
                MockOp::Committed(7),
                MockOp::Propose { anchor: 60, drawn: false },
                MockOp::VerifyGreedy(vec![60, 61]),
                MockOp::Commit(0),
            ]
        );

        // 5. Triggered on `next` in Decode::spec_round (kept == acc): commit(1) runs before force_close(next == 21).
        let (job, rx) = make_job(vec![1, 2], 20, vec![99], true, Some((1.0, 1.0, 9)), think(3));
        let mut b = MockDecodeBackend::new(2, 64);
        b.has_draft = true;
        b.first_logits = peaked_logits(32, 10);
        b.proposals = [super::Guess { ids: vec![20, 22], ..Default::default() }].into();
        b.verifies_sampled = [(1, 21)].into();
        b.force_close_next = [99].into();
        let mut st = Stats { think_left: Some(3), ..Stats::default() };
        let fin = run_decode(&mut b, &job, &mut st, k);
        drop(job);
        assert_eq!(fin, "stop");
        assert!(st.think_forced);
        assert_eq!(sent_tokens(rx), [10, 20, 21, 76, 77]);
        assert_eq!(
            *b.ops.borrow(),
            [
                MockOp::AfterPrefill { sampled: true },
                MockOp::Committed(2),
                MockOp::RoundRoom,
                MockOp::Committed(2),
                MockOp::Committed(2),
                MockOp::Propose { anchor: 10, drawn: false },
                MockOp::VerifySampled { step: vec![10, 20, 22], c0: 2, has_dist: false },
                MockOp::Commit(1),
                MockOp::ForceClose { t: 21, sampled: true },
            ]
        );
    }
}
