// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Q4-15: the engine thread for Qwen4. One session, with an optional DFlash2 draft, runs one request at a time:
//! a greedy request in speculative rounds (anchor and drafts verified in one launch, then committed) or in plain
//! steps, a sampled one in plain steps drawn on the host (Q4-21: from candidates found on the GPU with ASTRAL_Q4_GPU_SAMPLE=1,
//! in speculative rounds with ASTRAL_Q4_SPEC_SAMPLE=1). The prefill asks for a cancel before every launch, and a
//! request ends at its first stop token: nothing runs after it.

use crate::engine::{prefix_marks, Class, Engine, Event, Job, JobReceiver, MARK};
use astral_core::{AstralError, Result};
use astral_gpu::{Context, Event as GpuEvent, Stream};
use astral_model::qwen4::draft_ref::DraftSpec;
use astral_model::qwen4::hostpark::{self, HostStore};
use astral_model::qwen4::session::{Chain, HostParked, Parked, PrefixCache, Session, StateSlot, Weights, END_MARKS};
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
}

/// Q4-26: a shared prefix: its tokens and their [`prefix_marks`], its state on the host (no prompt-end checkpoint), when it was
/// last stored or used, and how often a request started from it.
struct Shared {
    tokens: Vec<u32>,
    marks: Vec<u64>,
    h: HostParked,
    at: Instant,
    hits: u64,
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

    /// Q4-24: whether upkeep has work in flight (a chunk being taken, a copy to wait for).
    fn busy(&self) -> bool {
        !self.retiring.is_empty() || self.host.as_ref().is_some_and(|h| h.hs.growing())
    }

    /// The device-parked state [`first_to_go`] picks off the device: to the host when the host tier holds it, else dropped. False
    /// when none is on the device.
    fn demote_one(&mut self, s: &Session) -> Result<bool> {
        let Some(i) = self.victim(true) else { return Ok(false) };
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
        let Some(ht) = self.host.as_mut() else { return Ok(false) };
        let ver = self.lanes[i].ver;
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
        let Some(j) = oldest(self.pool.iter().map(|e| e.at)) else { return false };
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
                self.pool.push(Shared { tokens: prefix.to_vec(), marks: prefix_marks(prefix), h, at: Instant::now(), hits: 0 });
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
        while self.pool.iter().any(|e| now.saturating_duration_since(e.at) >= ttl) {
            self.drop_shared();
        }
        let low = || hostpark::mem_available().is_some_and(|m| m < press);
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
    if let Some(mut chain) = lane {
        did = match (on_device, did.is_empty()) {
            (true, true) => "unparked",
            (true, false) => "switched",
            (false, true) => "unparked-host",
            (false, false) => "switched-host",
        };
        if let Some(h) = from_host {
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
                return Ok("unpark-failed");
            }
            chain.put_checkpoint(ck);
        }
        pc.put_chain(chain)?;
    } else if let Some(i) = shared {
        // Q4-26: a copy of the shared prefix (it stays in the pool); the conversation continues from its end. Making room may drop
        // shared prefixes, the least recently used first: this one is marked used before, and looked up again after.
        let t = Instant::now();
        park.pool[i].at = t;
        let (tokens, rows) = (park.pool[i].tokens.clone(), park.pool[i].h.pos() as usize);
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
            return Ok("unpark-failed");
        }
        pc.put_chain(Chain::prefix(tokens))?;
        did = if did.is_empty() { "pool" } else { "switched-pool" };
    }
    Ok(did)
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
        |mut b, rx| loop {
            // Q4-24: with a host tier, the queue is polled each minute so that host memory goes back while no request comes (each
            // second while a host chunk is being taken or a copy is to be waited for).
            let busy = b.park.as_ref().is_some_and(Park::busy);
            let job = match rx.recv_timeout(Duration::from_secs(if busy { 1 } else { 60 })) {
                Ok(Some(job)) => job,
                Ok(None) => {
                    if let Some(p) = b.park.as_mut() {
                        p.upkeep(false);
                        p.tidy();
                    }
                    continue;
                }
                Err(_) => break,
            };
            match run_job(&mut b, &job, &rx) {
                // Q4-25: it gave way at a launch boundary; what it computed is held as a conversation like any other.
                Ok(true) => rx.requeue(job),
                Ok(false) => {}
                Err(e) => {
                    let _ = job.tx.send(Event::Error(e.to_string()));
                }
            }
            after_job(&mut b);
            rx.publish(b.known());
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
    Ok(Backend { s, block, pc, gpu_sample: flag("ASTRAL_Q4_GPU_SAMPLE"), spec_sample: flag("ASTRAL_Q4_SPEC_SAMPLE"), spec_lead, park, log_tokens, log_rounds, lookup, known: VecDeque::new() })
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

/// Q4-24 diagnostics: `read_bytes` of /proc/self/io (what the process has read from storage, page cache hits not counted).
fn io_read_bytes() -> Option<u64> {
    let t = std::fs::read_to_string("/proc/self/io").ok()?;
    t.lines().find_map(|l| l.strip_prefix("read_bytes:"))?.trim().parse().ok()
}

/// Q4-24: after a request (its answer sent): host copies of the newly device-parked states, then the host tier's upkeep.
fn after_job(b: &mut Backend) {
    if let Some(p) = b.park.as_mut() {
        p.upkeep(false);
        if let Err(e) = p.write_behind(&b.s) {
            eprintln!("astral: host copy of parked conversations failed ({e})");
        }
        p.upkeep(false);
        p.tidy();
    }
}

/// Runs `job`; true when it gave way to a waiting one (Q4-25, [`JobReceiver::should_yield`]) before its prefill ended: the
/// state then holds the part of its prompt computed, and the job goes back to the queue.
fn run_job(b: &mut Backend, job: &Job, rx: &JobReceiver) -> Result<bool> {
    let (log_tokens, log_rounds, lookup_on) = (b.log_tokens, b.log_rounds, b.lookup.is_some());
    let end = |finish: &str, st: &Stats, committed: u64| {
        if let Some(trace) = &job.trace {
            let mut v = json!({
                "phase": "worker", "finish": finish, "committed_end": committed, "worker_enqueued_tokens": st.emitted,
                "mode": st.mode, "prompt_tokens": job.prompt.len(), "prefill_ms": st.prefill_ms, "decode_ms": st.decode_ms,
                "rounds": st.rounds, "accepted": st.accepted, "tokens": if log_tokens { json!(st.tokens) } else { serde_json::Value::Null }, "reuse": st.reuse, "reused_tokens": st.reused, "marks": st.marks, "sample_full_rows": st.sample_full_rows,
                "class": job.class.name(), "yields": job.yields, "begin_ms": st.begin_ms, "first_ms": st.first_ms, "park": st.park, "park_ms": st.park_ms, "parked": st.lanes, "host_parked": st.host, "park_moves": st.moves, "park_split_ms": st.split_ms, "grow_ms": st.grow_ms, "host_rows": st.host_rows, "io_read_bytes": st.io_read,
                "anchors": job.anchors, "pool": st.pool, "pool_ms": st.pool_ms, "pool_entries": st.pool_n,
            });
            if lookup_on {
                v["lookup_rounds"] = json!(st.lookups);
                v["lookup_accepted"] = json!(st.lookup_accepted);
            }
            if let Some(b) = &job.think {
                v["think_budget"] = json!(b.budget);
                v["think_tokens"] = json!(st.think_tokens);
                v["think_forced"] = json!(st.think_forced);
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
        return Ok(false);
    }
    if job.cancelled_in_queue() {
        return Ok(false);
    }
    // Q4-25: asked before each prefill launch with the prompt tokens left; true (the job gives way) is remembered.
    let yielded = Cell::new(false);
    let gate = |left: usize| {
        let y = rx.should_yield(job, left);
        yielded.set(y);
        y
    };
    let mut st = Stats { t_start: Some(Instant::now()), round_log: b.log_rounds.then(Vec::new), think_left: job.think.as_ref().map(|t| t.budget), ..Stats::default() };
    // Q4-24 diagnostics: the host table reads and the bytes the process read from storage during the request.
    astral_model::qwen4::session::take_host_rows();
    let io0 = io_read_bytes();
    let mut reset = false;
    let result = (|| {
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
        reset = true;
        run_tokens(b, job, &mut st, start, &gate)
    })();
    if yielded.get() && matches!(result, Ok("cancelled")) && !job.cancel.load(Ordering::Relaxed) {
        // Q4-25: the state holds the prompt's first `held` tokens; kept as that conversation's history, so that the switch of
        // the next request parks it and this job, back from the queue, continues it.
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
        return Ok(true);
    }
    if let Some(pc) = b.pc.as_mut() {
        match &result {
            Ok(f) if *f != "cancelled" => pc.finished(&b.s, &job.prompt, &st.tokens),
            _ => pc.forget(),
        }
        st.marks = pc.marks();
    }
    st.host_rows = astral_model::qwen4::session::take_host_rows();
    st.pool_n = b.park.as_ref().map_or(0, |p| p.pool.len());
    st.io_read = io0.zip(io_read_bytes()).map(|(a, z)| z.saturating_sub(a));
    end(result.as_ref().ok().copied().unwrap_or("error"), &st, if reset { b.s.committed() } else { 0 });
    let finish = result?;
    if finish != "cancelled" {
        let _ = job.tx.send(Event::Done { finish, cached: st.reused });
        // Q4-25: the conversation the state now holds, for the waiting jobs' costs.
        let mut held = job.prompt.clone();
        held.extend_from_slice(&st.tokens);
        held.truncate(b.s.committed() as usize);
        b.remember(prefix_marks(&held));
    }
    Ok(false)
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

fn run_tokens(b: &mut Backend, job: &Job, st: &mut Stats, start: usize, gate: &dyn Fn(usize) -> bool) -> Result<&'static str> {
    let Backend { s, block, pc, park, gpu_sample, spec_sample, spec_lead, lookup, .. } = b;
    let (gpu_sample, spec_sample, spec_lead, lookup) = (*gpu_sample, *spec_sample, *spec_lead, *lookup);
    let block = *block as u64;
    // Before each prefill launch: a cancel, or (Q4-25) the job giving way, with the prompt tokens left (launches of tmax).
    let (launches, tmax) = (Cell::new(0usize), s.tmax());
    let stop = || {
        if job.cancel.load(Ordering::Relaxed) {
            return true;
        }
        let n = launches.get();
        launches.set(n + 1);
        gate(job.prompt.len().saturating_sub(start + n * tmax))
    };
    let t0 = Instant::now();
    // Q4-26 (ASTRAL_Q4_PREFIX_POOL): a prompt is prefilled to each end of its leading system turns (`anchors`) that the state does
    // not hold yet, one after another, and the state at each is stored as a shared prefix (when the pool has none of it), so that
    // a new conversation of the same client starts from the longest it shares. A request that starts from the pool prefills the
    // rest in the same launches as one that stored it.
    let mut start = start;
    if let Some(p) = park.as_mut().filter(|p| p.pool_max > 0) {
        let min = p.pool_min;
        let anchors: Vec<usize> = job.anchors.iter().copied().filter(|&a| a >= min && a < job.prompt.len()).collect();
        for (i, &a) in anchors.iter().enumerate() {
            if a <= start {
                continue;
            }
            if s.prefill_until_marked(&job.prompt[start..a], &[], stop, &mut |_: &mut Session, _: usize| Ok(()))?.is_none() {
                return Ok("cancelled");
            }
            // The state at an anchor fewer than `min` tokens before the next is not stored (that one holds almost all of it); the
            // prefill is split there all the same, so that every path to the rest runs the same launches.
            let keep = anchors.get(i + 1).is_none_or(|&n| n - a >= min);
            let t = Instant::now();
            let stored = keep && p.store(s, &job.prompt[..a])?;
            st.pool = if stored || st.pool == "stored" { "stored" } else { "split" };
            st.pool_ms += t.elapsed().as_secs_f64() * 1e3;
            start = a;
        }
    }
    let start = start;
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
        if fin == Some("budget") {
            (t, fin) = force_close(s, job, st, t, Some(&sp))?;
        }
        if spec_sample && job.use_draft && s.draft().is_some() {
            st.mode = "spec-sampled";
            for _ in 0..spec_lead {
                if fin.is_some() {
                    break;
                }
                round_room(park, s)?;
                if s.committed() >= cap {
                    fin = Some("length");
                    break;
                }
                t = sampled_step(s, st, &sp, gpu_sample, t)?;
                fin = emit(job, st, t);
                if fin == Some("budget") {
                    (t, fin) = force_close(s, job, st, t, Some(&sp))?;
                }
            }
            let mut lk = lookup.map(|(n, min)| Lookup::new(n, min, (block - 1) as usize, &job.prompt, (job.prompt.len() + job.max_tokens).min(cap as usize)));
            while fin.is_none() {
                round_room(park, s)?;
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
                let spent = (fin == Some("budget")).then(|| if kept < acc { drafts[kept] } else { t });
                st.rounds += 1;
                st.accepted += acc;
                log_round(st, c0, drafts, acc, kept, looked, tp, tv);
                if let Some(last) = spent {
                    (t, fin) = force_close(s, job, st, last, Some(&sp))?;
                }
            }
            st.decode_ms = ms(td);
            return Ok(fin.unwrap_or("length"));
        }
        while fin.is_none() {
            round_room(park, s)?;
            if s.committed() >= cap {
                fin = Some("length");
                break;
            }
            t = sampled_step(s, st, &sp, gpu_sample, t)?;
            fin = emit(job, st, t);
            if fin == Some("budget") {
                (t, fin) = force_close(s, job, st, t, Some(&sp))?;
            }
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
    if fin == Some("budget") {
        (t, fin) = force_close(s, job, st, t, None)?;
    }
    if job.use_draft && s.draft().is_some() {
        st.mode = "spec";
        let mut lk = lookup.map(|(n, min)| Lookup::new(n, min, (block - 1) as usize, &job.prompt, (job.prompt.len() + job.max_tokens).min(cap as usize)));
        while fin.is_none() {
            round_room(park, s)?;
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
            let spent = (fin == Some("budget")).then(|| if kept < acc { drafts[kept] } else { t });
            st.rounds += 1;
            st.accepted += acc;
            log_round(st, c0, drafts, acc, kept, looked, tp, tv);
            if let Some(last) = spent {
                (t, fin) = force_close(s, job, st, last, None)?;
            }
        }
    } else {
        st.mode = "plain";
        while fin.is_none() {
            round_room(park, s)?;
            if s.committed() >= cap {
                fin = Some("length");
                break;
            }
            t = s.step_greedy(t)?;
            fin = emit(job, st, t);
            if fin == Some("budget") {
                (t, fin) = force_close(s, job, st, t, None)?;
            }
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
    use super::{emit_round, first_out, first_to_go, host_cands, judge, log_round, longest_prefix, oldest, pick, round_log_json, unit, CopyState, Lookup, Sampling, Stats, PARK_STALE};
    use crate::engine::{Event, Job};
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc};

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
}
