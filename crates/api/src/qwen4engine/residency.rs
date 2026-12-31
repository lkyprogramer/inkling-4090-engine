// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Where the conversations' states are: the session's own, those of the running requests between their turns, parked ones on the device and on
//! the host, shared prefixes, and the moves between them. What to compute, and for whom, is the parent module's.

use super::shelf::{Key, Shelf};
use super::{
    after_job, drop_turn, finish, hostpark, new_turn, over_already, Active, Backend, Chain, Checkpoint, Class, Context, GpuEvent, Held, HostMove, HostParked, HostStore, Job, JobReceiver, Parked,
    Phase, Prefill, PrefixCache, Session, StateSlot, Stream,
};
use crate::engine::{prefix_marks, JobCandidate};
use astral_core::{AstralError, Result};
use astral_model::qwen4::hostpark::Extent;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Q4-23: conversations parked on the device ([`Session::park`]), so that a request of one of them (the main session's after a
/// subagent's, or a subagent's after another's) continues it instead of a cold prefill. Q4-24 (`ASTRAL_Q4_HOST_PARK`): and below
/// them a host tier ([`HostTier`]): a conversation that needs to leave the device goes there instead of being dropped.
pub(super) struct Park {
    pub(super) lanes: Shelf<Lane>,
    /// Device bytes the parked states may take (`ASTRAL_Q4_PARK`, MiB).
    pub(super) budget: usize,
    /// A conversation is parked when a request would leave at least this many of its tokens (`ASTRAL_Q4_PARK_MIN`, default 8192).
    pub(super) min: usize,
    pub(super) clock: u64,
    pub(super) host: Option<HostTier>,
    /// Q4-24: lanes the last switch moved to the host and dropped, for the request log.
    pub(super) moves: (usize, usize),
    /// Q4-24: the last switch's milliseconds in demotions (host copies waited for or made, chunks taken at once) and in the
    /// restore from the host, for the request log.
    pub(super) split_ms: (f64, f64),
    /// Q4-24: device-parked states let go of (unparked or dropped) while their host copies were still being written: their memory
    /// goes once those copies end ([`Park::reap`]), so that the request does not wait for them.
    pub(super) retiring: Vec<(Parked, HostCopy)>,
    /// Q4-26 (`ASTRAL_Q4_PREFIX_POOL=<n>`, with the host tier; 0: off): shared prefixes (a prompt's leading system turns, which a
    /// client sends alike in each new conversation) on the host, at most `pool_max`, the least recently used going first.
    pub(super) pool: Shelf<Shared>,
    pub(super) pool_max: usize,
    /// Q4-26 (`ASTRAL_Q4_PREFIX_MIN=<tokens>`, default 1024): the shortest prefix stored.
    pub(super) pool_min: usize,
    /// `ASTRAL_Q4_PREFIX_FIRST=1` (default off): of two ends of leading system turns fewer than `pool_min` tokens apart the first is stored,
    /// not the second ([`spaced`]).
    pub(super) pool_first: bool,
    /// KV-1 (`ASTRAL_Q4_KVPOOL`): device-parked conversations stay where they ran, in the session's block pool ([`Tier::Slot`]).
    pub(super) pooled: bool,
    /// KV-1: whether the last request of the session's own conversation was a background one.
    pub(super) bg: bool,
    /// KV-2: complete host copies of lanes still on the device, by their keys, so that such a lane leaves without a copy; and the one
    /// being written between the turns.
    pub(super) copies: Vec<(Key<Lane>, HostParked)>,
    pub(super) out: Option<Leaving>,
    // Both ends of a running slot copy whose stream failed to drain.
    pub(super) quarantined: Vec<(Box<Kept>, Vec<Extent>)>,
    // Both ends of a host restore whose back stream failed to drain.
    pub(super) quarantined_back: Vec<QuarantinedBack>,
}

/// Both ends of an undrained host restore held until [`HostTier::back`] synchronizes.
pub(super) struct QuarantinedBack {
    pub(super) slot: StateSlot,
    pub(super) held: Held,
    pub(super) ck: Option<Checkpoint>,
    pub(super) from: From,
}

/// KV-2: a state on its way to the host.
pub(super) struct Leaving {
    pub(super) what: Goes,
    // A stop can fail after clearing pending pieces. This copy must never be published.
    stopping: bool,
    pub(super) h: HostParked,
    pub(super) mv: HostMove,
}

/// KV-2: what leaves: a copy of the lane of this key, or the running request of this id.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Goes {
    Lane(Key<Lane>),
    Run(u64),
}

/// Q4-26: a shared prefix: its tokens and their [`prefix_marks`], its state on the host (no prompt-end checkpoint), when it was
/// last stored or used, and how often a request started from it.
pub(super) struct Shared {
    pub(super) tokens: Vec<u32>,
    /// Requests of other salts do not get it.
    pub(super) salt: u64,
    pub(super) marks: Vec<u64>,
    pub(super) h: HostParked,
    pub(super) at: Instant,
    pub(super) hits: u64,
    /// KV-2: requests its state is on its way to: it stays until then.
    pub(super) pins: usize,
}

/// Q4-26: of `prefixes`, the longest that `prompt` extends (shorter than it), as (tokens, its name).
pub(super) fn longest_prefix<'a, K: Ord>(prefixes: impl Iterator<Item = (K, &'a [u32])>, prompt: &[u32]) -> Option<(usize, K)> {
    prefixes.filter(|(_, p)| !p.is_empty() && p.len() < prompt.len() && prompt.starts_with(p)).map(|(k, p)| (p.len(), k)).max()
}

/// Of the ascending `ends` of a prompt's leading system turns, those a shared prefix is stored at when each has to add at least `min` tokens
/// to the one before it (the first: to nothing). A client sends the tools alike in every conversation; the system messages after them may
/// name its working directory, so that a prefix up to their end is of no use to another conversation: the earlier end goes first.
pub(super) fn spaced(ends: impl Iterator<Item = usize>, min: usize) -> Vec<usize> {
    let mut at = 0;
    ends.filter(|&e| {
        let far = e >= at + min;
        if far {
            at = e;
        }
        far
    })
    .collect()
}

fn prefix_gone() -> AstralError {
    AstralError::Invalid("the shared prefix was dropped for room".into())
}

pub(super) fn lane_gone() -> AstralError {
    AstralError::Invalid("host park: lane gone".into())
}

/// Q4-26: the name of the oldest of `times`.
pub(super) fn oldest<K>(times: impl Iterator<Item = (K, Instant)>) -> Option<K> {
    times.min_by_key(|&(_, t)| t).map(|(k, _)| k)
}

/// Q4-24 (`ASTRAL_Q4_HOST_PARK=<MiB>`, with PARK): parked states in page-locked host memory, taken as needed.
pub(super) struct HostTier {
    pub(super) hs: HostStore,
    /// The stream host copies of device-parked states are written on, after a request ([`Park::write_behind`]).
    pub(super) copy: Stream,
    /// KV-2: the stream states come back on while others run.
    pub(super) back: Stream,
    pub(super) ctx: Arc<Context>,
    /// An empty host chunk goes back after this long (`ASTRAL_Q4_HOST_PARK_IDLE`, s, default 600).
    pub(super) idle: Duration,
    /// A host-parked conversation unused this long is dropped (`ASTRAL_Q4_HOST_PARK_TTL`, s, default 7200).
    pub(super) ttl: Duration,
    /// Host-parked conversations are dropped while the host's available memory is under this many bytes: the floor plus the host
    /// tables ([`Session::host_table_bytes`]), whose page cache it counts.
    pub(super) press: usize,
    /// `ASTRAL_Q4_HOST_PARK_AHEAD=1` (default off): every device-parked state is copied to the host after the request that parked
    /// it ([`Park::write_behind`]) with chunks for the whole device budget held ahead, so that a demotion only frees device memory.
    /// Off: a state is copied when it is demoted (at once), and after the first demotion the chunks the next one needs are held
    /// ahead.
    pub(super) ahead: bool,
}

pub(super) struct Lane {
    pub(super) chain: Chain,
    pub(super) state: Tier,
    pub(super) used: u64,
    pub(super) at: Instant,
    /// KV-1: its last request was a background one.
    pub(super) bg: bool,
}

/// Q4-24: where a parked state is (a few lanes at a time: the variants' sizes do not matter).
#[allow(clippy::large_enum_variant)]
pub(super) enum Tier {
    /// On the device; `copy`: its host copy, written or being written.
    Dev { p: Parked, copy: Option<HostCopy> },
    /// Only on the host (the chain's prompt-end checkpoint too).
    Host(HostParked),
    /// KV-1: on the device where it ran.
    Slot(StateSlot),
}

/// Q4-24: a host copy of a device-parked state, written on the copy stream before `done`.
pub(super) struct HostCopy {
    pub(super) h: HostParked,
    pub(super) complete: bool,
    pub(super) done: GpuEvent,
}

impl HostCopy {
    /// Waits for its copies.
    pub(super) fn settle(&mut self) -> Result<()> {
        if !self.complete {
            self.done.synchronize()?;
            self.complete = true;
        }
        Ok(())
    }
}

impl Lane {
    /// Device bytes it holds.
    pub(super) fn bytes(&self) -> usize {
        match &self.state {
            Tier::Dev { p, .. } => p.bytes() + self.chain.bytes(),
            Tier::Slot(sl) => sl.bytes() + self.chain.bytes(),
            Tier::Host(_) => 0,
        }
    }

    /// Prompt tokens `prompt` would skip on it.
    pub(super) fn hit(&self, prompt: &[u32], salt: u64) -> usize {
        match &self.state {
            Tier::Dev { .. } | Tier::Slot(_) => self.chain.hit_of(prompt, salt),
            Tier::Host(h) => self.chain.hit_with(prompt, salt, h.has_chain_checkpoint()),
        }
    }

    pub(super) fn on_device(&self) -> bool {
        !matches!(self.state, Tier::Host(_))
    }
}

/// A parked conversation unused for this many requests goes first when room is needed.
pub(super) const PARK_STALE: u64 = 64;

/// Device bytes left free beside a new parked state (the next prompt-end checkpoint and other small allocations).
pub(super) const PARK_SLACK: usize = 256 << 20;

/// Q4-23 / Q4-24: the lane that goes first when room is needed, of `(name, last use, held tokens)`: a stale one (unused for more
/// than PARK_STALE requests at `clock`) first, then the one holding the fewest tokens (the cheapest to prefill again).
pub(super) fn first_to_go<K>(clock: u64, lanes: impl Iterator<Item = (K, u64, usize)>) -> Option<K> {
    lanes.min_by_key(|&(_, used, held)| (clock.saturating_sub(used) <= PARK_STALE, held)).map(|(k, _, _)| k)
}

/// KV-1: rows mapped past what a request needs now, so that its decode seldom stops for a block.
pub(super) const ROWS_AHEAD: usize = 4096;

/// KV-1: a decode round starts with at least this many rows mapped past the boundary (a round, and a forced end of thinking).
pub(super) const ROWS_ROUND: usize = 256;

/// KV-1: whether a conversation is one of those that leave the block pool last: an interactive one that is not stale.
pub(super) fn stays(clock: u64, used: u64, bg: bool) -> bool {
    !bg && clock.saturating_sub(used) <= PARK_STALE
}

/// KV-1: the device-parked conversation that leaves the block pool first, of `(name, last use, background)`: a background or stale
/// one before an interactive one ([`stays`]), then the least recently used.
pub(super) fn first_out<K>(clock: u64, lanes: impl Iterator<Item = (K, u64, bool)>) -> Option<K> {
    lanes.min_by_key(|&(_, used, bg)| (stays(clock, used, bg), used)).map(|(k, _, _)| k)
}

impl Park {
    /// KV-1: the session's K / V rows below `rows` mapped, parked conversations leaving the device for them as needed.
    pub(super) fn grow(&mut self, s: &mut Session, rows: usize) -> Result<()> {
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
    pub(super) fn fresh(&mut self, s: &mut Session) -> Result<Option<StateSlot>> {
        loop {
            if let Some(sl) = s.fresh_state()? {
                return Ok(Some(sl));
            }
            match self.victim(true).and_then(|k| self.lanes.get(k)) {
                None => return Ok(None),
                Some(l) if self.bg && stays(self.clock, l.used, l.bg) => return Ok(None),
                Some(_) => self.demote_one(s)?,
            };
        }
    }

    /// Device bytes of the parked states (those let go of whose copies have not ended too).
    pub(super) fn bytes(&self) -> usize {
        self.lanes.values().map(Lane::bytes).sum::<usize>() + self.retiring.iter().map(|(p, _)| p.bytes()).sum::<usize>()
    }

    /// Q4-24: lanes on the device and their bytes; lanes on the host, host bytes in use and taken.
    pub(super) fn stats(&self) -> ((usize, usize), (usize, usize, usize)) {
        let dev = self.lanes.values().filter(|l| l.on_device()).count();
        let host = self.host.as_ref().map_or((0, 0, 0), |h| (self.lanes.len() - dev, h.hs.used(), h.hs.allocated()));
        ((dev, self.bytes()), host)
    }

    pub(super) fn victim(&self, on_device: bool) -> Option<Key<Lane>> {
        if self.pooled && on_device {
            return first_out(self.clock, self.lanes.iter().filter(|(_, l)| l.on_device()).map(|(k, l)| (k, l.used, l.bg)));
        }
        first_to_go(self.clock, self.lanes.iter().filter(|(_, l)| l.on_device() == on_device).map(|(k, l)| (k, l.used, l.chain.held())))
    }

    /// Moves device-parked states to the host (or drops them) until `need` more device bytes fit the budget; the states let go of
    /// are waited for only when nothing else can go.
    pub(super) fn make_room(&mut self, s: &Session, need: usize) -> Result<()> {
        self.reap(false);
        while self.bytes() + need > self.budget {
            if !self.demote_one(s)? && !self.reap(true) {
                break;
            }
        }
        Ok(())
    }

    /// As [`Park::make_room`], until the device has `need` bytes free.
    pub(super) fn free_device(&mut self, s: &Session, need: usize) -> Result<()> {
        self.reap(false);
        while s.device_free()? < need {
            if !self.demote_one(s)? && !self.reap(true) {
                break;
            }
        }
        Ok(())
    }

    /// Q4-24: frees the states let go of whose copies have ended (with `wait`: all, after waiting). Returns whether any was freed.
    pub(super) fn reap(&mut self, wait: bool) -> bool {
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
    pub(super) fn host_want(&self) -> usize {
        let Some(ht) = self.host.as_ref() else { return 0 };
        if !self.lanes.values().any(|l| l.at.elapsed() < ht.idle) {
            return 0;
        }
        if ht.ahead {
            self.budget
        } else if ht.hs.allocated() > 0 {
            self.victim(true).and_then(|k| self.lanes.get(k)).map_or(0, Lane::bytes)
        } else {
            0
        }
    }

    /// Q4-24: frees what [`Park::reap`] can without waiting, and takes host chunks ahead ([`HostStore::grow_ahead`]); a new chunk
    /// is started only with `spawn` (when a request starts).
    pub(super) fn upkeep(&mut self, spawn: bool) {
        self.reap(false);
        let want = self.host_want();
        if let Some(ht) = self.host.as_mut() {
            ht.hs.grow_ahead(want, spawn);
        }
    }

    /// KV-2: up to `budget` more bytes of the state on its way to the host (`usize::MAX`: all of it, returning when done). A lane's
    /// finished copy goes to [`Park::copies`]; true when a running request's did (it stays in [`Park::out`]).
    pub(super) fn pump_out(&mut self, budget: usize) -> Result<bool> {
        if self.out.as_ref().is_some_and(|o| o.stopping) {
            self.stop_out()?;
            return Ok(false);
        }
        let (Some(o), Some(ht)) = (self.out.as_mut(), self.host.as_mut()) else { return Ok(false) };
        let done = if budget == usize::MAX { o.mv.flush(&mut ht.hs, &ht.copy).map(|()| true) } else { o.mv.pump(&mut ht.hs, &ht.copy, budget) };
        match (done, o.what) {
            (Ok(false), _) => Ok(false),
            (Ok(true), Goes::Run(_)) => Ok(true),
            (Ok(true), Goes::Lane(k)) => {
                if let Some(o) = self.out.take() {
                    self.copies.push((k, o.h));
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
    pub(super) fn stop_out(&mut self) -> Result<()> {
        if let (Some(o), Some(ht)) = (self.out.as_mut(), self.host.as_mut()) {
            // Do not lose the only reference to the destination if the stream cannot drain.
            o.stopping = true;
            o.mv.stop(&ht.copy)?;
            if let Some(o) = self.out.take() {
                o.h.release(&mut ht.hs);
            }
        }
        Ok(())
    }

    /// KV-2: gives back the copies of lanes that run again or are gone.
    pub(super) fn sweep(&mut self) -> Result<()> {
        let there = |k: Key<Lane>, lanes: &Shelf<Lane>| lanes.get(k).is_some_and(|l| matches!(l.state, Tier::Slot(_)));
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

    pub(super) fn copied(&self, k: Key<Lane>) -> bool {
        self.copies.iter().any(|c| c.0 == k)
    }

    /// Q4-24: whether upkeep has work in flight (a chunk being taken, a copy to wait for).
    pub(super) fn busy(&self) -> bool {
        !self.retiring.is_empty() || self.host.as_ref().is_some_and(|h| h.hs.growing())
    }

    /// The device-parked state [`first_to_go`] picks off the device: to the host when the host tier holds it, else dropped. False
    /// when none is on the device.
    pub(super) fn demote_one(&mut self, s: &Session) -> Result<bool> {
        match self.victim(true) {
            Some(i) => self.demote(s, i),
            None => Ok(false),
        }
    }

    /// Device-parked lane `k` off the device, as [`Park::demote_one`].
    pub(super) fn demote(&mut self, s: &Session, k: Key<Lane>) -> Result<bool> {
        let t = Instant::now();
        let moved = self.move_to_host(s, k);
        self.split_ms.0 += t.elapsed().as_secs_f64() * 1e3;
        if moved? {
            self.moves.0 += 1;
        } else {
            match self.lanes.take(k).ok_or_else(lane_gone)? {
                Lane { state: Tier::Slot(sl), .. } => s.release_state(sl)?,
                l => self.release(l.state),
            }
            self.moves.1 += 1;
        }
        Ok(true)
    }

    /// Q4-24: lane `k` (on the device) to the host: its written-back copy when it has one, else a copy now (host-parked lanes dropped for
    /// room). False when the host tier cannot hold it.
    fn move_to_host(&mut self, s: &Session, k: Key<Lane>) -> Result<bool> {
        if self.out.as_ref().is_some_and(|o| o.what == Goes::Lane(k)) {
            self.pump_out(usize::MAX)?;
        }
        let lane = self.lanes.get_mut(k).ok_or_else(lane_gone)?;
        if let Some(j) = self.copies.iter().position(|c| c.0 == k) {
            let (_, h) = self.copies.swap_remove(j);
            drop(lane.chain.take_checkpoint());
            if let Tier::Slot(sl) = std::mem::replace(&mut lane.state, Tier::Host(h)) {
                s.release_copied(sl)?;
            }
            return Ok(true);
        }
        if self.host.is_none() {
            return Ok(false);
        }
        let copy = match &mut lane.state {
            Tier::Dev { copy, .. } => copy.take(),
            Tier::Slot(_) => None,
            Tier::Host(_) => return Ok(true),
        };
        let h = match copy {
            Some(mut c) => {
                c.settle()?;
                c.h
            }
            None => match self.copy_now(s, k)? {
                Some(h) => h,
                None => return Ok(false),
            },
        };
        let lane = self.lanes.get_mut(k).ok_or_else(lane_gone)?;
        drop(lane.chain.take_checkpoint());
        if let Tier::Slot(sl) = std::mem::replace(&mut lane.state, Tier::Host(h)) {
            s.release_state(sl)?;
        }
        Ok(true)
    }

    /// Q4-24: a host copy of device-parked lane `k`, made now (returns once done); host-parked lanes are dropped while the host tier has no
    /// room for it. None when it still has none.
    fn copy_now(&mut self, s: &Session, k: Key<Lane>) -> Result<Option<HostParked>> {
        loop {
            let (Some(ht), Some(lane)) = (self.host.as_mut(), self.lanes.get(k)) else { return Ok(None) };
            let h = match &lane.state {
                Tier::Dev { p, .. } => s.park_to_host(p, lane.chain.checkpoint(), &mut ht.hs, &ht.copy, true)?,
                Tier::Slot(sl) => s.slot_to_host(sl, lane.chain.checkpoint(), &mut ht.hs, &ht.copy, true)?,
                Tier::Host(_) => return Ok(None),
            };
            if let Some(h) = h {
                ht.copy.synchronize()?;
                return Ok(Some(h));
            }
            if !self.drop_hosted() {
                return Ok(None);
            }
        }
    }

    /// Q4-24: makes room on the host: a host-parked conversation goes ([`first_to_go`]), or (Q4-26) once none is left a shared prefix. False
    /// when there is neither.
    pub(super) fn drop_hosted(&mut self) -> bool {
        let Some(k) = self.victim(false) else { return self.drop_shared() };
        self.discard(k);
        self.moves.1 += 1;
        true
    }

    /// Q4-24: the session's state straight to the host (when the device cannot hold it), host-parked lanes dropped for room.
    pub(super) fn park_direct(&mut self, s: &mut Session, chain: &Chain) -> Result<Option<HostParked>> {
        loop {
            let Some(ht) = self.host.as_mut() else { return Ok(None) };
            if let Some(h) = s.park_host_direct(chain.checkpoint(), &mut ht.hs)? {
                return Ok(Some(h));
            }
            if !self.drop_hosted() {
                return Ok(None);
            }
        }
    }

    /// Drops lane `k` (its host memory back once its copies are done).
    pub(super) fn discard(&mut self, k: Key<Lane>) {
        if let Some(l) = self.lanes.take(k) {
            self.release(l.state);
        }
    }

    /// Q4-26: the shared prefixes' tokens.
    pub(super) fn prefixes(&self, salt: u64) -> impl Iterator<Item = (Key<Shared>, &[u32])> {
        self.pool.iter().filter(move |(_, e)| e.salt == salt).map(|(k, e)| (k, e.tokens.as_slice()))
    }

    /// KV-2: the shared prefix `k` stays until [`Park::unpin`]: a request starts from it. Its tokens' number.
    pub(super) fn pin(&mut self, k: Key<Shared>) -> Option<usize> {
        let e = self.pool.get_mut(k)?;
        (e.at, e.pins, e.hits) = (Instant::now(), e.pins + 1, e.hits + 1);
        Some(e.tokens.len())
    }

    pub(super) fn unpin(&mut self, k: Key<Shared>) {
        if let Some(e) = self.pool.get_mut(k) {
            e.pins = e.pins.saturating_sub(1);
        }
    }

    /// Q4-26: drops the least recently used shared prefix that no request is starting from; false when there is none.
    pub(super) fn drop_shared(&mut self) -> bool {
        let free = self.pool.iter().filter(|(_, e)| e.pins == 0).map(|(k, e)| (k, e.at));
        let oldest = oldest(free);
        let Some(e) = oldest.and_then(|k| self.pool.take(k)) else { return false };
        if let Some(ht) = self.host.as_mut() {
            e.h.release(&mut ht.hs);
        }
        true
    }

    /// Q4-26: the session's state, which holds `prefix` (and nothing after it), stored as a shared prefix on the host unless one
    /// holds it already: past `pool_max` the least recently used goes first, and when the host tier has no room the oldest go
    /// (parked conversations stay). Returns whether it was stored.
    pub(super) fn store(&mut self, s: &mut Session, prefix: &[u32], salt: u64) -> Result<bool> {
        if self.pool_max == 0 || self.pool.values().any(|e| e.salt == salt && e.tokens == prefix) {
            return Ok(false);
        }
        while self.pool.len() >= self.pool_max {
            if !self.drop_shared() {
                return Ok(false);
            }
        }
        loop {
            let Some(ht) = self.host.as_mut() else { return Ok(false) };
            if let Some(h) = s.park_host_direct(None, &mut ht.hs)? {
                self.pool.put(Shared { tokens: prefix.to_vec(), salt, marks: prefix_marks(prefix, salt), h, at: Instant::now(), hits: 0, pins: 0 });
                return Ok(true);
            }
            if !self.drop_shared() {
                return Ok(false);
            }
        }
    }

    /// Lets go of a parked state: a device one whose host copy is still being written goes once the copy ends ([`Park::reap`]).
    pub(super) fn release(&mut self, t: Tier) {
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
    pub(super) fn write_behind(&mut self, s: &Session) -> Result<usize> {
        let Some(ht) = self.host.as_mut().filter(|h| h.ahead) else { return Ok(0) };
        let mut n = 0;
        for (_, l) in self.lanes.iter_mut() {
            let Tier::Dev { p, copy } = &mut l.state else { continue };
            if copy.is_some() {
                continue;
            }
            let Some(h) = s.park_to_host(p, l.chain.checkpoint(), &mut ht.hs, &ht.copy, false)? else { break };
            let done = GpuEvent::new_untimed(&ht.ctx)?;
            done.record(&ht.copy)?;
            *copy = Some(HostCopy { h, complete: false, done });
            n += 1;
        }
        Ok(n)
    }

    /// Q4-24: drops host-parked conversations unused for the TTL, and more while the host's available memory is under half the
    /// floor; gives back host chunks empty for the idle time beyond what [`Park::host_want`] holds (all at once under that pressure).
    pub(super) fn tidy(&mut self) {
        let want = self.host_want();
        let Some(ht) = self.host.as_ref() else { return };
        let (ttl, idle, press) = (ht.ttl, ht.idle, ht.press);
        let now = Instant::now();
        while let Some(k) = self.lanes.find(|l| !l.on_device() && now.saturating_duration_since(l.at) >= ttl) {
            self.discard(k);
        }
        // Q4-26: a shared prefix unused for the TTL goes too.
        while self.pool.values().any(|e| now.saturating_duration_since(e.at) >= ttl) && self.drop_shared() {}
        let low = || hostpark::mem_available().is_some_and(|m| m < press);
        // KV-2: copies of what is on the device too are the first to go.
        if let Some(ht) = self.host.as_mut().filter(|_| !self.copies.is_empty() && low()) {
            for (_, h) in self.copies.drain(..) {
                h.release(&mut ht.hs);
            }
        }
        while low() {
            match self.victim(false) {
                Some(k) => self.discard(k),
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
            let drained = h.copy.synchronize().is_ok();
            let back_drained = h.back.synchronize().is_ok();
            let keep_copy = !drained && (!self.quarantined.is_empty() || self.out.is_some());
            let keep_back = !back_drained && !self.quarantined_back.is_empty();
            if keep_copy {
                if let Some(Goes::Lane(k)) = self.out.as_ref().map(|o| o.what) {
                    std::mem::forget(self.lanes.take(k));
                }
                // At shutdown there will be no further opportunity to prove the copy finished.
                std::mem::forget(std::mem::take(&mut self.quarantined));
            }
            if keep_back {
                std::mem::forget(std::mem::take(&mut self.quarantined_back));
            }
            if keep_copy || keep_back {
                std::mem::forget(self.host.take());
            }
        }
    }
}

/// [`switch`]'s first half: parks the session's conversation of `n` tokens (on the device, else on the host, else it is dropped).
/// Returns what it did ("" for nothing).
pub(super) fn park_held(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, n: usize) -> Result<&'static str> {
    let mut did = "";
    // The budget counts the lanes without the target (its buffers go once it is unparked below), but until then they are still
    // on the device: the copy must also fit in what the device has free now, with PARK_SLACK to spare. Lanes leave the device
    // (Q4-24: to the host when it has a tier) only when that lets it fit (the budget first, then the free memory).
    let need = s.park_bytes(n);
    if need <= park.budget && s.device_free()? + park.bytes() >= need + PARK_SLACK {
        park.make_room(s, need)?;
        park.free_device(s, need + PARK_SLACK)?;
    }
    let (used, at) = (park.clock, Instant::now());
    if park.bytes() + need <= park.budget && s.device_free()? >= need + PARK_SLACK {
        match s.park() {
            Ok(p) => {
                let chain = pc.take_chain()?;
                park.lanes.put(Lane { chain, state: Tier::Dev { p, copy: None }, used, at, bg: park.bg });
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
                park.lanes.put(Lane { chain, state: Tier::Host(h), used, at, bg: park.bg });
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
pub(super) fn switch(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, prompt: &[u32], salt: u64) -> Result<&'static str> {
    park.clock += 1;
    park.moves = (0, 0);
    park.split_ms = (0.0, 0.0);
    park.upkeep(true);
    let here = pc.hit(prompt, salt);
    let best = park.lanes.iter().map(|(k, l)| (l.hit(prompt, salt), k)).filter(|&(h, _)| h > here).max();
    // Q4-26: a shared prefix the prompt extends, when it skips more than the session's state and the parked conversations would.
    // Making room below may drop it: [`shared_back`] then finds nothing under its key.
    let shared = longest_prefix(park.prefixes(salt), prompt).filter(|&(h, _)| h > here && best.is_none_or(|(b, _)| h > b)).map(|(_, k)| k);
    if let Some(e) = shared.and_then(|k| park.pool.get_mut(k)) {
        e.at = Instant::now();
    }
    let best = if shared.is_some() { None } else { best };
    let held = pc.parkable(s);
    let lose = held.map_or(0, |n| n.saturating_sub(here));
    let keep = held.is_some() && lose >= park.min && (best.is_some() || shared.is_some() || here < park.min);
    if best.is_none() && shared.is_none() && !keep {
        return Ok("");
    }
    let target = best.and_then(|(_, k)| park.lanes.take(k).map(|l| (k, l)));
    if park.pooled {
        return switch_pool(s, pc, park, held.filter(|_| keep), target.map(|t| t.1), shared);
    }
    let mut did = "";
    if keep && let Some(n) = held {
        match park_held(s, pc, park, n) {
            Ok(d) => did = d,
            Err(e) => {
                // The target stays parked: only its unpark below takes its device or host memory over.
                if let Some((k, l)) = target {
                    park.lanes.put_back(k, l);
                }
                return Err(e);
            }
        }
    }
    if let Some((k, mut l)) = target {
        // The session's own conversation (if not parked) is overwritten from here.
        match pc.take_chain() {
            Ok(c) => drop(c),
            Err(e) => {
                park.lanes.put_back(k, l);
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
    } else if let Some(k) = shared {
        drop(pc.take_chain()?);
        if !shared_back(s, pc, park, k)? {
            return Ok("unpark-failed");
        }
        did = if did.is_empty() { "pool" } else { "switched-pool" };
    }
    Ok(did)
}

/// KV-1 (`ASTRAL_Q4_KVPOOL`): [`switch`] once it knows what to do, with states in the block pool: `keep` (its tokens) parks the
/// session's conversation where it is; then the session runs on `target`'s state, on the shared prefix `shared`, or on an empty one.
/// Only a conversation coming from or going to the host is copied.
pub(super) fn switch_pool(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, keep: Option<usize>, target: Option<Lane>, shared: Option<Key<Shared>>) -> Result<&'static str> {
    // The state the session goes on with: the target's own, a fresh one beside a kept conversation, or (None) the current one.
    let (mut lane, mut next, mut from_host) = (None, None, None);
    match target {
        Some(Lane { chain, state: Tier::Slot(sl), .. }) => (lane, next) = (Some(chain), Some(sl)),
        Some(Lane { chain, state: Tier::Host(h), .. }) => (lane, from_host) = (Some(chain), Some(h)),
        Some(Lane { state: Tier::Dev { .. }, .. }) => return Err(AstralError::Invalid("a copied lane with a KV pool".into())),
        None => {}
    }
    let on_device = next.is_some();
    let mut did = match leave_state(s, pc, park, keep, next) {
        Ok(d) => d,
        Err(e) => {
            if let (Some(h), Some(ht)) = (from_host, park.host.as_mut()) {
                h.release(&mut ht.hs);
            }
            return Err(e);
        }
    };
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
    } else if let Some(k) = shared {
        if !shared_back(s, pc, park, k)? {
            return Ok("unpark-failed");
        }
        did = if did.is_empty() { "pool" } else { "switched-pool" };
    }
    Ok(did)
}

/// [`switch_pool`]'s first half: the session leaves its state, kept as a parked conversation when `keep` (its tokens) says so, and goes on
/// with `next`, else with a fresh one beside the kept one, else with the one it has. Returns what it did ("" for nothing).
fn leave_state(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, keep: Option<usize>, mut next: Option<StateSlot>) -> Result<&'static str> {
    let mut did = "";
    if keep.is_some() && next.is_none() {
        next = park.fresh(s)?;
    }
    let old = pc.take_chain()?;
    match (keep, next) {
        (Some(_), Some(sl)) => {
            let sl = s.swap_state(sl)?;
            park.lanes.put(Lane { chain: old, state: Tier::Slot(sl), used: park.clock, at: Instant::now(), bg: park.bg });
            did = "parked";
        }
        (None, Some(sl)) => {
            drop(old);
            let sl = s.swap_state(sl)?;
            s.release_state(sl)?;
        }
        (Some(n), None) => {
            // No room for a second state (or not before an interactive one left): to the host, as without a pool.
            match park.park_direct(s, &old) {
                Ok(Some(h)) => {
                    let mut chain = old;
                    drop(chain.take_checkpoint());
                    park.lanes.put(Lane { chain, state: Tier::Host(h), used: park.clock, at: Instant::now(), bg: park.bg });
                    did = "parked-host";
                }
                Ok(None) => eprintln!("astral: no host room to park {n} tokens; the conversation is dropped"),
                Err(e) => eprintln!("astral: host park of {n} tokens failed ({e}); the conversation is dropped"),
            }
        }
        (None, None) => drop(old),
    }
    Ok(did)
}

/// KV-1: the host-parked conversation `h` (its history `chain`) back into the session's state. False when that failed: the state is then
/// an empty one.
pub(super) fn lane_back(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, mut chain: Chain, h: HostParked) -> Result<bool> {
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

/// Q4-26 / KV-1: a copy of the shared prefix `k` (it stays in the pool) into the session's state; the conversation continues from its end.
/// False when that failed, as [`lane_back`]. It stays while room is made for it.
fn shared_back(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, k: Key<Shared>) -> Result<bool> {
    let t = Instant::now();
    let mut ck = None;
    let r = match park.pin(k) {
        Some(rows) => {
            let room = park.grow(s, rows);
            park.unpin(k);
            room.and_then(|()| match (park.pool.get(k), &park.host) {
                (Some(e), Some(ht)) => s.unpark_host(&e.h, &ht.hs, &mut ck).map(|()| Chain::prefix(e.tokens.clone(), e.salt)),
                _ => Err(prefix_gone()),
            })
        }
        None => Err(prefix_gone()),
    };
    park.split_ms.1 = t.elapsed().as_secs_f64() * 1e3;
    drop(ck);
    match r {
        Ok(chain) => {
            pc.put_chain(chain)?;
            Ok(true)
        }
        Err(err) => {
            s.reset()?;
            eprintln!("astral: shared prefix restore failed ({err}); cold start");
            Ok(false)
        }
    }
}

/// KV-1: before a decode round: rows mapped past the boundary (nothing without a pool, or while enough are).
pub(super) fn round_room(park: &mut Option<Park>, s: &mut Session) -> Result<()> {
    if let Some(p) = park.as_mut().filter(|p| p.pooled) {
        let (at, cap) = (s.committed() as usize, s.capacity as usize);
        if s.rows_ready() < (at + ROWS_ROUND).min(cap) {
            p.grow(s, at + ROWS_AHEAD)?;
        }
    }
    Ok(())
}

/// KV-2: where the state of a running request is.
pub(super) enum Place {
    /// The session runs on it.
    Here,
    /// On the device, between its turns.
    Aside(Box<Kept>),
    /// On the device, on its way to the host ([`Park::out`]): no turns.
    Leaving(Box<Kept>),
    /// Both ends of its failed copy are quarantined. End the request on the next turn.
    CopyFailed,
    /// On the host, until the block pool has room for it again.
    Host(Box<(HostParked, Held)>),
    /// On its way from the host: no turns yet.
    Coming(Box<Coming>),
}

/// KV-2: a state being filled from the host while others run.
pub(super) struct Coming {
    pub(super) slot: StateSlot,
    pub(super) held: Held,
    pub(super) ck: Option<Checkpoint>,
    pub(super) from: From,
    pub(super) mv: HostMove,
    pub(super) t: Instant,
}

/// KV-2: what it is filled from: a conversation of its own, or a shared prefix (pinned meanwhile).
pub(super) enum From {
    Own(HostParked),
    Shared(Key<Shared>),
}

impl From {
    /// The state on the host it is filled from (None: the shared prefix is gone, which its pin rules out).
    fn state<'a>(&'a self, park: Option<&'a Park>) -> Option<&'a HostParked> {
        match self {
            From::Own(h) => Some(h),
            From::Shared(k) => park.and_then(|p| p.pool.get(*k)).map(|e| &e.h),
        }
    }
}

pub(super) struct Kept {
    pub(super) slot: StateSlot,
    pub(super) held: Held,
}

pub(super) fn no_pool() -> AstralError {
    AstralError::Invalid("sessions taking turns need the KV pool, parking and the prefix cache".into())
}

/// KV-2: whether it can take a turn.
pub(super) fn runs(a: &Active) -> bool {
    matches!(a.place, Place::Here | Place::Aside(_))
}

pub(super) fn level(run: &[Active], class: Class) -> f64 {
    run.iter().filter(|a| a.job.class == class && runs(a)).map(|a| a.vt).min_by(f64::total_cmp).unwrap_or(0.0)
}

pub(super) fn index(run: &[Active], id: u64) -> Option<usize> {
    run.iter().position(|a| a.id == id)
}

/// KV-2: the request `id` is over; the finished conversation is parked when another one's turn comes ([`enter`]).
pub(super) fn end_turns(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>, id: u64, result: Result<&'static str>) {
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
        Place::CopyFailed => {
            drop_turn(b, a, result);
            return;
        }
        Place::Leaving(k) => {
            if let Some(park) = b.park.as_mut()
                && let Err(e) = park.stop_out()
                && let Some(o) = park.out.take()
            {
                eprintln!("astral: {e}");
                park.quarantined.push((k, o.h.into_extents()));
                drop_turn(b, a, result);
                return;
            }
            Some((Some(k.slot), k.held, None))
        }
        Place::Coming(c) => {
            let Coming { slot, held, ck, from, mut mv, .. } = *c;
            if let Some(park) = b.park.as_mut()
                && let Some(Err(e)) = park.host.as_ref().map(|ht| mv.stop(&ht.back))
            {
                eprintln!("astral: {e}");
                park.quarantined_back.push(QuarantinedBack { slot, held, ck, from });
                drop_turn(b, a, result);
                return;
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
pub(super) fn came_from(park: Option<&mut Park>, from: From) -> Option<HostParked> {
    match from {
        From::Own(h) => Some(h),
        From::Shared(k) => {
            if let Some(p) = park {
                p.unpin(k);
            }
            None
        }
    }
}

/// KV-2: the session runs on `slot` and `held` from here. What it ran on waits aside when it is a running request's; a finished
/// conversation's is parked where it is when a later request can continue it.
pub(super) fn enter(b: &mut Backend, run: &mut [Active], mut slot: StateSlot, mut held: Held) -> Result<()> {
    let (Some(pc), Some(park)) = (b.pc.as_mut(), b.park.as_mut()) else { return Err(no_pool()) };
    if let Some(a) = run.iter_mut().find(|a| matches!(a.place, Place::Here)) {
        if let Err(e) = b.s.exchange_state(&mut slot) {
            let _ = pc.chain_of(held);
            return Err(e);
        }
        pc.exchange(&mut held);
        a.place = Place::Aside(Box::new(Kept { slot, held }));
        return Ok(());
    }
    let keep = pc.parkable(&b.s).is_some() || pc.rewindable(&b.s);
    let old = match b.s.swap_state(slot) {
        Ok(old) => old,
        Err(e) => {
            // The incoming Held may own a checkpoint still being read on the mark stream.
            let _ = pc.chain_of(held);
            return Err(e);
        }
    };
    pc.exchange(&mut held);
    let chain = pc.chain_of(held)?;
    if keep {
        park.lanes.put(Lane { chain, state: Tier::Slot(old), used: park.clock, at: Instant::now(), bg: park.bg });
    } else {
        drop(chain);
        b.s.release_state(old)?;
    }
    Ok(())
}

/// KV-2: the session runs on the state of `id`, which is on the device. False when that failed: the request is then over (its client told).
pub(super) fn activate(b: &mut Backend, run: &mut Vec<Active>, id: u64) -> bool {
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
pub(super) fn set_aside(b: &mut Backend, run: &mut [Active], id: u64) -> Result<bool> {
    let (Some(pc), Some(park)) = (b.pc.as_mut(), b.park.as_mut()) else { return Err(no_pool()) };
    let Some(a) = run.iter_mut().find(|a| a.id == id) else { return Ok(false) };
    let Place::Aside(k) = &mut a.place else { return Ok(false) };
    b.s.settle_slots(&mut [&mut k.slot])?;
    let h = loop {
        let Some(ht) = park.host.as_mut() else { return Ok(false) };
        let mut pending = Vec::new();
        match b.s.park_running(&k.slot, k.held.checkpoint(), &mut ht.hs, &ht.copy, &mut pending) {
            Ok(Some(h)) => break h,
            Ok(None) => {}
            Err(e) => {
                if !pending.is_empty() {
                    quarantine(park, a, pending);
                }
                return Err(e);
            }
        }
        if !park.drop_hosted() {
            return Ok(false);
        }
    };
    // Only the slot copy is complete. A mark from any conversation may still be pending.
    if let Err(e) = pc.release_marks(&mut k.held) {
        h.release(&mut park.host.as_mut().ok_or_else(no_pool)?.hs);
        return Err(e);
    }
    let slot = on_host(a, h);
    b.s.release_state(slot)?;
    a.since = Some(Instant::now());
    a.st.suspends.0 += 1;
    Ok(true)
}

/// A failed slot wait cannot turn the source back into a runnable slot.
fn quarantine(park: &mut Park, a: &mut Active, h: Vec<Extent>) {
    let (Place::Aside(k) | Place::Leaving(k)) = std::mem::replace(&mut a.place, Place::CopyFailed) else {
        unreachable!("only a device state can leave for the host");
    };
    park.quarantined.push((k, h));
}

pub(super) fn reap_failed_copies(b: &mut Backend) {
    let (Some(park), Some(pc)) = (&mut b.park, &mut b.pc) else { return };
    if !park.quarantined.is_empty()
        && let Some(ht) = &mut park.host
        && ht.copy.synchronize().is_ok()
    {
        for (k, extents) in park.quarantined.drain(..) {
            for e in extents {
                ht.hs.free(e);
            }
            if let Err(e) = pc.chain_of(k.held) {
                eprintln!("astral: {e}");
            }
            if let Err(e) = b.s.release_state(k.slot) {
                eprintln!("astral: {e}");
            }
        }
    }
    if !park.quarantined_back.is_empty() && park.host.as_ref().is_some_and(|ht| ht.back.synchronize().is_ok()) {
        for q in std::mem::take(&mut park.quarantined_back) {
            drop(q.ck);
            if let (Some(h), Some(ht)) = (came_from(Some(park), q.from), park.host.as_mut()) {
                h.release(&mut ht.hs);
            }
            if let Err(e) = pc.chain_of(q.held) {
                eprintln!("astral: {e}");
            }
            if let Err(e) = b.s.release_state(q.slot) {
                eprintln!("astral: {e}");
            }
        }
    }
}

/// Commit a completed copy after both waits succeeded. No fallible work while ownership changes.
fn on_host(a: &mut Active, h: HostParked) -> StateSlot {
    let (Place::Aside(mut k) | Place::Leaving(mut k)) = std::mem::replace(&mut a.place, Place::Here) else {
        unreachable!("only a device slot can leave for the host");
    };
    k.held.put_checkpoint(None);
    a.place = Place::Host(Box::new((h, k.held)));
    k.slot
}

/// KV-2: the parked conversation that leaves the device last, after running background requests: the interactive one used last, while
/// no interactive request runs or asks.
pub(super) fn firm(park: &Park, run: &[Active], class: Class) -> Option<Key<Lane>> {
    let stay = |l: &Lane| l.on_device() && stays(park.clock, l.used, l.bg);
    let idle = class != Class::Interactive && !run.iter().any(|a| a.job.class == Class::Interactive);
    park.lanes.iter().filter(|(_, l)| idle && stay(l)).max_by_key(|(_, l)| l.used).map(|(k, _)| k)
}

/// KV-2: the parked conversation on the device that leaves first, short of the [`firm`] one; with `copied` of those with a complete host
/// copy, which leave without one being made.
pub(super) fn spare_lane(park: &Park, run: &[Active], class: Class, copied: bool) -> Option<Key<Lane>> {
    let last = firm(park, run, class);
    let of = park.lanes.iter().filter(|&(k, l)| l.on_device() && Some(k) != last && park.copied(k) == copied);
    first_out(park.clock, of.map(|(k, l)| (k, l.used, l.bg)))
}

/// KV-2: one conversation off the device, for a request of the class: parked ones first ([`first_out`]) up to the [`firm`] one, then
/// running background requests (the newest first), then the firm one, then, for an interactive request, the newest other
/// interactive one. False when there is none.
pub(super) fn space(b: &mut Backend, run: &mut [Active], class: Class) -> Result<bool> {
    if b.park.as_ref().is_some_and(|p| p.out.as_ref().is_some_and(|o| matches!(o.what, Goes::Run(_)))) {
        go_out(b, run, usize::MAX)?;
        return Ok(true);
    }
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    if let Some(k) = spare_lane(park, run, class, true).or_else(|| spare_lane(park, run, class, false)) {
        return park.demote(&b.s, k);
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
pub(super) fn make_rows(b: &mut Backend, run: &mut [Active], rows: usize, class: Class) -> Result<bool> {
    while !b.s.reserve_rows(rows)? {
        if !space(b, run, class)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// KV-2: pool room for the session's device checkpoint while it has none. Without it the checkpoint is made beside the pool, which
/// works but takes device memory nobody counted: only when nothing can leave.
pub(super) fn make_checkpoint_room(b: &mut Backend, run: &mut [Active], class: Class) -> Result<()> {
    while !b.pc.as_ref().is_some_and(PrefixCache::has_checkpoint) && b.s.pool_bytes().0 < b.s.pool_fixed().0 {
        if !space(b, run, class)? {
            eprintln!("astral: no pool room for a checkpoint; it is made beside the pool");
            break;
        }
    }
    Ok(())
}

/// KV-2: an empty state beside the others, as [`make_rows`].
pub(super) fn make_state(b: &mut Backend, run: &mut [Active], class: Class) -> Result<Option<StateSlot>> {
    loop {
        if let Some(sl) = b.s.fresh_state()? {
            return Ok(Some(sl));
        }
        if !space(b, run, class)? {
            return Ok(None);
        }
    }
}

/// Pool bytes before the saturating subtraction. Moving a slot can still fail at execution time (for example, a full host tier).
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Room {
    pub(super) free: usize,
    pub(super) lanes: usize,
    pub(super) aside: usize,
    pub(super) growth: usize,
}

impl Room {
    pub(super) fn available(&self) -> usize {
        (self.free + self.lanes + self.aside).saturating_sub(self.growth)
    }
}

/// KV-2: pool bytes a request of the class can get now: the free ones and those of what [`space`] would move for it, except that a new
/// background request moves no running one and not the [`firm`] conversation; less what the running ones on the device still take: rows
/// to grow by, and the checkpoint of one that has none yet (it is made in the prefill). With `copied`, of the parked ones only those
/// with a host copy; without the one named `own`.
pub(super) fn room(b: &Backend, run: &[Active], class: Class, copied: bool, own: Option<Key<Lane>>) -> usize {
    room_balance(b, run, class, copied, own).available()
}

pub(super) fn room_balance(b: &Backend, run: &[Active], class: Class, copied: bool, own: Option<Key<Lane>>) -> Room {
    let Some(park) = b.park.as_ref() else { return Room::default() };
    let any = class == Class::Interactive;
    let last = firm(park, run, class);
    let lanes: usize = park.lanes.iter().filter(|&(k, _)| Some(k) != last && Some(k) != own && (!copied || park.copied(k))).map(|(_, l)| l.bytes()).sum();
    let aside = |a: &Active| match &a.place {
        Place::Aside(k) if any && a.job.class == Class::Background => k.slot.bytes(),
        _ => 0,
    };
    let (ck, rows) = (b.s.pool_fixed().0, b.s.pool_need(ROWS_AHEAD) - b.s.pool_need(0));
    let takes = |a: &Active| match &a.place {
        Place::Here => rows + if b.pc.as_ref().is_some_and(PrefixCache::has_checkpoint) { 0 } else { ck },
        Place::Aside(k) => rows + if k.held.checkpoint().is_some() { 0 } else { ck },
        Place::Coming(c) => rows + if c.ck.is_some() { 0 } else { ck },
        Place::Host(_) | Place::Leaving(_) | Place::CopyFailed => 0,
    };
    let growth: usize = run.iter().map(takes).sum();
    Room { free: b.s.pool_bytes().0, lanes, aside: run.iter().map(aside).sum(), growth }
}

fn restore_rows(prompt: usize, h: &HostParked) -> usize {
    prompt.max(h.pos() as usize) + ROWS_AHEAD
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Start {
    Lane(Key<Lane>),
    Shared(Key<Shared>),
    Cold,
}

/// A fresh prompt, an entire old host history, or the additional bytes for an already resident lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Charge {
    Prompt,
    Restore,
    Grow,
}

/// Rows requested before the pool applies its capacity cap, and the byte comparison that decides this candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StartCheck {
    pub(super) charge: Charge,
    pub(super) rows: usize,
    pub(super) need: usize,
    pub(super) available: usize,
}

impl StartCheck {
    pub(super) fn fits(self) -> bool {
        self.need <= self.available
    }
}

/// Pick the longest usable hit before taking a lane or pinning a prefix. A host
/// checkpoint can rewind only after the entire old answer has been mapped.
fn start_plan(b: &Backend, run: &[Active], job: &Job, copied: bool) -> Option<(Start, Option<Key<Lane>>)> {
    choose_start(b, run, job, copied, |_, _, _| {})
}

/// Visit only the candidates actually checked, with the hit length and the decisive charge. The online caller keeps no trace.
/// When even the prompt does not fit, skip the shared scan and the full host sizing, as neither can improve on that bound.
pub(super) fn choose_start(b: &Backend, run: &[Active], job: &Job, copied: bool, mut visit: impl FnMut(Start, usize, StartCheck)) -> Option<(Start, Option<Key<Lane>>)> {
    let park = b.park.as_ref()?;
    let available = room(b, run, job.class, copied, None);
    let rows = job.prompt.len() + ROWS_AHEAD;
    let prompt = StartCheck { charge: Charge::Prompt, rows, need: b.s.pool_need(rows), available };
    let fresh = prompt.fits();
    visit(Start::Cold, 0, prompt);
    let mut skipped = None;
    let best = park
        .lanes
        .iter()
        .filter_map(|(k, l)| {
            let hit = l.hit(&job.prompt, job.salt);
            if hit == 0 {
                return None;
            }
            let check = match &l.state {
                Tier::Host(h) if fresh && h.pos() as usize > job.prompt.len() => {
                    let rows = restore_rows(job.prompt.len(), h);
                    StartCheck { charge: Charge::Restore, rows, need: b.s.pool_need(rows), available }
                }
                Tier::Host(_) => prompt,
                // Do not count a resident lane's blocks both as owned and as reclaimable.
                _ if !fresh => StartCheck { charge: Charge::Grow, rows, need: prompt.need.saturating_sub(l.bytes()), available: room(b, run, job.class, copied, Some(k)) },
                _ => prompt,
            };
            visit(Start::Lane(k), hit, check);
            let usable = check.fits();
            if !usable && !l.on_device() {
                skipped = skipped.max(Some((hit, k)));
            }
            usable.then_some((hit, k))
        })
        .max();
    let protect = skipped.map(|(_, k)| k);
    // Shared entries hold precisely their prefix, never a past answer.
    if fresh && let Some((hit, k)) = longest_prefix(park.prefixes(job.salt), &job.prompt) {
        visit(Start::Shared(k), hit, prompt);
        if best.is_none_or(|(n, _)| hit > n) {
            return Some((Start::Shared(k), protect));
        }
    }
    best.map(|(_, k)| Start::Lane(k)).or_else(|| fresh.then_some(Start::Cold)).map(|plan| (plan, protect))
}

/// O(1) available pool bytes when excluding resident lane `k` from `base` (computed for `own = None`).
fn room_without(base: &Room, park: &Park, last: Option<Key<Lane>>, only_copies: bool, k: Key<Lane>, l: &Lane) -> usize {
    let sub = if Some(k) != last && (!only_copies || park.copied(k)) { l.bytes() } else { 0 };
    (base.free + (base.lanes - sub) + base.aside).saturating_sub(base.growth)
}

/// Single-pass resident-lane fit check when `!fresh`: skips `Tier::Host` lanes, checks the O(1) byte bound before
/// calling `l.hit`, stops at the first matching resident lane that fits now, and evaluates `copied = false` in the same
/// pass when `check_uncopied` is true.
#[allow(clippy::too_many_arguments)]
fn resident_fits(park: &Park, last: Option<Key<Lane>>, base_now: &Room, base_all: &Room, need: usize, prompt: &[u32], salt: u64, copied: bool, check_uncopied: bool) -> (bool, bool) {
    let mut fits_uncopied = false;
    for (k, l) in park.lanes.iter() {
        if !l.on_device() {
            continue;
        }
        let grow_need = need.saturating_sub(l.bytes());
        let can_now = grow_need <= room_without(base_now, park, last, copied, k, l);
        let can_uncopied = check_uncopied && !fits_uncopied && grow_need <= room_without(base_all, park, last, false, k, l);
        if !can_now && !can_uncopied {
            continue;
        }
        if l.hit(prompt, salt) > 0 {
            if can_now {
                return (true, false);
            }
            fits_uncopied = true;
        }
    }
    (false, fits_uncopied)
}

fn enough_prompt(b: &Backend, run: &[Active], class: Class, need: usize, job: Option<(&[u32], u64)>) -> bool {
    let (Some(t), Some(park)) = (b.turns.as_ref(), b.park.as_ref()) else { return false };
    let copied = class == Class::Background && !t.at_once && run.iter().any(runs);
    let base_now = room_balance(b, run, class, copied, None);
    let room_now = base_now.available();
    // If a cold start fits we can defer prefix matching until the job is selected.
    if need <= room_now {
        return true;
    }
    let check_short = copied && !t.short.get() && park.out.is_none();
    let base_all = if check_short { room_balance(b, run, class, false, None) } else { Room::default() };
    let room_all = if check_short { base_all.available() } else { room_now };
    let cold_uncopied = check_short && need <= room_all;
    let check_uncopied = check_short && !cold_uncopied && room_all > room_now;
    let (fits_now, fits_uncopied) = match job {
        Some((prompt, salt)) => {
            let last = firm(park, run, class);
            resident_fits(park, last, &base_now, &base_all, need, prompt, salt, copied, check_uncopied)
        }
        None => (false, false),
    };
    if fits_now {
        return true;
    }
    if cold_uncopied || fits_uncopied {
        t.short.set(true);
    }
    false
}

/// Whether a request of `need` pool bytes has room (for `job`: what its prompt and [`ROWS_AHEAD`] need); with a job the same answer as
/// whether [`choose_start`] finds it a start. Background requests wait for copies to be written between turns when needed.
pub(super) fn enough(b: &Backend, run: &[Active], class: Class, need: usize, job: Option<&Job>) -> bool {
    enough_prompt(b, run, class, need, job.map(|j| (&*j.prompt, j.salt)))
}

/// KV-2: takes jobs from the queue while one may run beside those running: at most [`Turns::max`], a place always left for an
/// interactive one, and only when its prompt has room.
pub(super) fn admit(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>) {
    let max = b.turns.as_ref().map_or(1, |t| t.max);
    let mut direct = false;
    while !run.is_empty() && run.len() < max {
        let bg = run.iter().filter(|a| a.job.class == Class::Background).count();
        let fits = |j: &JobCandidate| {
            let bgj = j.class == Class::Background;
            let need = b.s.pool_need(j.prompt.len() + ROWS_AHEAD);
            !(bgj && bg + 1 >= max) && (!direct || need <= b.s.pool_bytes().0) && enough_prompt(b, run, j.class, need, Some((&j.prompt, j.salt)))
        };
        let Some(job) = rx.try_recv_admit(fits) else { return };
        if over_already(b, &job) {
            continue;
        }
        let mut a = new_turn(b, run, job);
        match begin_beside(b, run, &mut a) {
            Ok(true) => run.push(a),
            Ok(false) => {
                // Host pressure prevented a move. Give smaller jobs a turn. If even
                // a direct allocation failed (e.g. slot count), wait for progress.
                rx.put_back(a.job);
                if direct {
                    return;
                }
                direct = true;
            }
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
pub(super) fn begin_beside(b: &mut Backend, run: &mut [Active], a: &mut Active) -> Result<bool> {
    let t = Instant::now();
    let class = a.job.class;
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    (park.moves, park.split_ms) = ((0, 0), (0.0, 0.0));
    park.upkeep(true);
    let copied = class == Class::Background && !b.turns.as_ref().is_some_and(|t| t.at_once) && run.iter().any(runs);
    let Some((plan, protect)) = start_plan(b, run, &a.job, copied) else { return Ok(false) };
    // A fallback can itself need a host allocation. Do not evict the longer
    // answer we just chose to preserve, even if that means waiting a turn.
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    let saved = protect.and_then(|k| park.lanes.take(k).map(|lane| (k, lane)));
    let result = start_beside(b, run, a, plan, t);
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    if let Some((k, lane)) = saved {
        park.lanes.put_back(k, lane);
    }
    if matches!(result, Ok(true)) {
        park.clock += 1;
    }
    result
}

fn start_beside(b: &mut Backend, run: &mut [Active], a: &mut Active, plan: Start, t: Instant) -> Result<bool> {
    let class = a.job.class;
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    if let Start::Lane(k) = plan
        && park.lanes.get(k).is_some_and(Lane::on_device)
    {
        let mut lane = park.lanes.take(k).ok_or_else(lane_gone)?;
        let ready = park.sweep().and_then(|()| {
            let Tier::Slot(sl) = &mut lane.state else { return Err(AstralError::Invalid("a copied lane with a KV pool".into())) };
            let checkpoint = if lane.chain.checkpoint().is_none() { b.s.pool_fixed().0 } else { 0 };
            while !b.s.reserve_slot_rows(sl, a.job.prompt.len() + ROWS_AHEAD)? || b.s.pool_bytes().0 < checkpoint {
                if !space(b, run, class)? {
                    return Ok(false);
                }
            }
            Ok(true)
        });
        if !matches!(ready, Ok(true)) {
            b.park.as_mut().ok_or_else(no_pool)?.lanes.put_back(k, lane);
            return ready;
        }
        let Tier::Slot(sl) = lane.state else { unreachable!() };
        a.st.park = "switched";
        enter(b, run, sl, Held::of(lane.chain))?;
    } else {
        park.sweep()?;
        let tried_restore = !matches!(plan, Start::Cold);
        if come(b, run, a, plan, t)? {
            return Ok(true);
        }
        // Establish the cold path's actual capacity before exchanging states. Mapping
        // the rows here would map them twice: reset in open_turn trims them to zero.
        let need = b.s.pool_need(a.job.prompt.len() + ROWS_AHEAD);
        while b.s.pool_bytes().0 < need {
            if tried_restore || !space(b, run, class)? {
                return Ok(false);
            }
        }
        let Some(slot) = make_state(b, run, class)? else { return Ok(false) };
        enter(b, run, slot, Held::default())?;
    }
    a.st.park_ms = t.elapsed().as_secs_f64() * 1e3;
    open_turn(b, run, a)?;
    Ok(true)
}

pub(super) fn no_room() -> AstralError {
    AstralError::Invalid("the KV pool has no room for the request".into())
}

/// KV-2: a state for `rows` rows and a checkpoint beside the others, as [`make_state`].
pub(super) fn make_slot(b: &mut Backend, run: &mut [Active], rows: usize, class: Class) -> Result<Option<StateSlot>> {
    let Some(mut sl) = make_state(b, run, class)? else { return Ok(None) };
    while !b.s.reserve_slot_rows(&mut sl, rows)? {
        if !space(b, run, class)? {
            b.s.release_state(sl)?;
            return Ok(None);
        }
    }
    // Even a shared prefix with no saved checkpoint needs room for one at prefill.
    while b.s.pool_bytes().0 < b.s.pool_fixed().0 {
        if !space(b, run, class)? {
            b.s.release_state(sl)?;
            return Ok(None);
        }
    }
    Ok(Some(sl))
}

/// Plan a return from the host before transferring ownership to the request. Room
/// includes slots that may themselves need a host allocation. If that fails, restore
/// the cache entry and let the shorter prompt start cold. Driver errors are fatal.
fn come(b: &mut Backend, run: &mut [Active], a: &mut Active, plan: Start, t: Instant) -> Result<bool> {
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    let prompt = a.job.prompt.len();
    let (lane, rows) = match plan {
        Start::Cold => return Ok(false),
        Start::Lane(k) => {
            let Some(Lane { state: Tier::Host(h), .. }) = park.lanes.get(k) else { return Err(lane_gone()) };
            let rows = restore_rows(prompt, h);
            (Some(park.lanes.take(k).ok_or_else(lane_gone)?), rows)
        }
        Start::Shared(k) => {
            park.pin(k).ok_or_else(prefix_gone)?;
            (None, prompt + ROWS_AHEAD)
        }
    };
    let staged = make_slot(b, run, rows, a.job.class).and_then(|slot| {
        let Some(slot) = slot else { return Ok(None) };
        let h = match (&lane, &plan) {
            (Some(Lane { state: Tier::Host(h), .. }), _) => Some(h),
            (_, Start::Shared(k)) => b.park.as_ref().and_then(|p| p.pool.get(*k)).map(|e| &e.h),
            _ => None,
        };
        match h.ok_or_else(prefix_gone).and_then(|h| b.s.slot_from_host_later(&slot, h)) {
            Ok(Some((mv, ck))) => Ok(Some((slot, mv, ck))),
            other => {
                b.s.release_state(slot)?;
                other.map(|_| None)
            }
        }
    });
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    let (slot, mv, ck) = match staged {
        Ok(Some(ready)) => ready,
        other => {
            match (plan, lane) {
                (Start::Lane(k), Some(lane)) => park.lanes.put_back(k, lane),
                (Start::Shared(k), _) => park.unpin(k),
                _ => return Err(no_pool()),
            }
            return other.map(|_| false);
        }
    };
    let (from, chain) = match (plan, lane) {
        (Start::Lane(_), Some(Lane { chain, state: Tier::Host(h), .. })) => (From::Own(h), chain),
        (Start::Shared(k), _) => {
            let tokens = park.pool.get(k).ok_or_else(prefix_gone)?.tokens.clone();
            (From::Shared(k), Chain::prefix(tokens, a.job.salt))
        }
        _ => return Err(no_pool()),
    };
    a.st.park = if matches!(from, From::Own(_)) { "switched-host" } else { "switched-pool" };
    a.st.park_ms = t.elapsed().as_secs_f64() * 1e3;
    a.opened = false;
    a.place = Place::Coming(Box::new(Coming { slot, held: Held::of(chain), ck, from, mv, t }));
    Ok(true)
}

/// KV-2: `a`'s prefill set up on its state, which the session runs on: [`begin`]'s second half.
pub(super) fn open_turn(b: &mut Backend, run: &mut [Active], a: &mut Active) -> Result<()> {
    (a.began, a.opened) = (true, true);
    let class = a.job.class;
    let (n, how) = b.pc.as_mut().ok_or_else(no_pool)?.begin(&mut b.s, &a.job.prompt, a.job.salt)?;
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
pub(super) fn go_out(b: &mut Backend, run: &mut [Active], budget: usize) -> Result<()> {
    let (Some(pc), Some(park)) = (b.pc.as_mut(), b.park.as_mut()) else { return Err(no_pool()) };
    let mut r = park.pump_out(budget);
    if r.is_err()
        && let Some(Goes::Run(id)) = park.out.as_ref().map(|o| o.what)
        && let Some(a) = run.iter_mut().find(|a| a.id == id)
        && let Some(o) = park.out.take()
    {
        // Even stop_out failed. The copy can still access both buffers.
        quarantine(park, a, o.h.into_extents());
    }
    if let Ok(true) = r {
        let out = park.out.as_ref().ok_or_else(no_pool)?;
        let a = run.iter_mut().find(|a| out.what == Goes::Run(a.id)).ok_or_else(no_pool)?;
        let Place::Leaving(k) = &mut a.place else { return Err(no_pool()) };
        // The completed slot copy is safe to return even if the separate mark stream failed.
        // Let the original slot run again instead of retrying a broken stream on every turn.
        let ready = pc.release_marks(&mut k.held);
        let o = park.out.take().ok_or_else(no_pool)?;
        if let Err(e) = ready {
            o.h.release(&mut park.host.as_mut().ok_or_else(no_pool)?.hs);
            r = Err(e);
        } else {
            let slot = on_host(a, o.h);
            b.s.release_copied(slot)?;
            a.since = Some(Instant::now());
            a.st.suspends.0 += 1;
        }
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
pub(super) fn move_along(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>, ms: f64) {
    let pace = b.turns.as_ref().map_or(0, |t| t.pace);
    let budget = if ms.is_finite() { ((ms / 8.0 * pace as f64) as usize).clamp(pace, 40 * pace) << 20 } else { usize::MAX };
    if let Err(e) = go_out(b, run, budget) {
        eprintln!("astral: a copy to the host between the turns failed ({e})");
    }
    while let Some(id) = run.iter().find(|a| matches!(a.place, Place::CopyFailed)).map(|a| a.id) {
        end_turns(b, rx, run, id, Err(AstralError::Invalid("slot copy to host failed".into())));
    }
    reap_failed_copies(b);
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
pub(super) fn arrive(b: &mut Backend, run: &mut [Active], id: u64) -> Result<()> {
    let vt = index(run, id).map_or(0.0, |i| level(run, run[i].job.class));
    let Some(a) = run.iter_mut().find(|a| a.id == id) else { return Ok(()) };
    let Place::Coming(c) = &mut a.place else { return Ok(()) };
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    let h = c.from.state(Some(park)).ok_or_else(prefix_gone)?;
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
pub(super) fn write_ahead(b: &mut Backend, run: &[Active]) -> Result<()> {
    let low = b.s.pool_bytes().0 < b.s.pool_need(2 * ROWS_AHEAD);
    let (Some(t), Some(park)) = (b.turns.as_mut(), b.park.as_mut()) else { return Ok(()) };
    let short = t.short.take();
    t.at_once = false;
    park.sweep()?;
    if park.out.is_some() || !(short || low) {
        return Ok(());
    }
    let Some((k, lane)) = spare_lane(park, run, Class::Background, false).and_then(|k| park.lanes.get(k).map(|l| (k, l))) else { return Ok(()) };
    let Some(ht) = park.host.as_mut() else {
        t.at_once = true;
        return Ok(());
    };
    let Tier::Slot(sl) = &lane.state else { return Ok(()) };
    match b.s.slot_to_host_later(sl, lane.chain.checkpoint(), &mut ht.hs, &ht.copy)? {
        Some((h, mv)) => park.out = Some(Leaving { stopping: false, what: Goes::Lane(k), h, mv }),
        None => {
            // Host memory for it is taken on another thread; when none can be, the copy is made when the room is needed.
            ht.hs.grow_ahead(lane.bytes(), true);
            t.at_once = !ht.hs.growing();
        }
    }
    Ok(())
}

/// KV-2: the running request `id`, between its turns, leaves for the host between the others' turns. False when that cannot start now.
pub(super) fn leave(b: &mut Backend, run: &mut [Active], id: u64) -> Result<bool> {
    let park = b.park.as_mut().ok_or_else(no_pool)?;
    let (Some(a), Some(ht), None) = (run.iter_mut().find(|a| a.id == id), park.host.as_mut(), &park.out) else { return Ok(false) };
    let Place::Aside(k) = &mut a.place else { return Ok(false) };
    b.s.settle_slots(&mut [&mut k.slot])?;
    let Some((h, mv)) = b.s.slot_to_host_later(&k.slot, k.held.checkpoint(), &mut ht.hs, &ht.copy)? else {
        ht.hs.grow_ahead(k.slot.bytes(), true);
        return Ok(false);
    };
    park.out = Some(Leaving { stopping: false, what: Goes::Run(id), h, mv });
    if let Place::Aside(k) = std::mem::replace(&mut a.place, Place::Here) {
        a.place = Place::Leaving(k);
    }
    Ok(true)
}

/// KV-2: the session's rows below `rows` mapped while there are still enough for many rounds: from what is free or leaves without a copy;
/// else copies start, a running background request's when no parked conversation is left to go.
pub(super) fn grow_early(b: &mut Backend, run: &mut [Active], id: u64, rows: usize, class: Class) -> Result<()> {
    while !b.s.reserve_rows(rows)? {
        let park = b.park.as_mut().ok_or_else(no_pool)?;
        if let Some(k) = spare_lane(park, run, class, true) {
            park.demote(&b.s, k)?;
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
pub(super) fn back_from_host(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>) {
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
        if !alone && !enough(b, run, class, b.s.pool_need(pos + 2 * ROWS_AHEAD), None) {
            return;
        }
        match resume(b, run, id) {
            Ok(true) => {}
            // Leave the original host state in place while other requests make
            // progress. If every request is parked there is nothing to wait for.
            Ok(false) if run.iter().any(|a| !matches!(a.place, Place::Host(_))) => return,
            Ok(false) => end_turns(b, rx, run, id, Err(no_room())),
            Err(e) => end_turns(b, rx, run, id, Err(e)),
        }
    }
}

/// KV-2: the request `id`, on the host, gets a state again; its copies run between the others' turns.
fn resume(b: &mut Backend, run: &mut [Active], id: u64) -> Result<bool> {
    let Some(a) = run.iter().find(|a| a.id == id) else { return Ok(false) };
    let Place::Host(p) = &a.place else { return Ok(false) };
    // In its prefill it needs the rows of its whole prompt.
    let (class, rows) = (a.job.class, (p.0.pos() as usize).max(a.job.prompt.len()) + ROWS_AHEAD);
    let mut slot = make_slot(b, run, rows, class)?;
    if slot.is_none() && !run.iter().any(|a| matches!(a.place, Place::Here)) {
        // The conversation that just ended still holds the session's state: it goes rather than this one waits for ever.
        drop(b.pc.as_mut().ok_or_else(no_pool)?.take_chain()?);
        b.s.reset()?;
        slot = make_slot(b, run, rows, class)?;
    }
    let Some(slot) = slot else { return Ok(false) };
    let a = run.iter_mut().find(|a| a.id == id).ok_or_else(no_pool)?;
    let Place::Host(p) = &a.place else { return Err(no_pool()) };
    let (mv, ck) = match b.s.slot_from_host_later(&slot, &p.0) {
        Ok(Some(x)) => x,
        other => {
            b.s.release_state(slot)?;
            return other.map(|_| false);
        }
    };
    if let Place::Host(p) = std::mem::replace(&mut a.place, Place::Here) {
        let (h, held) = *p;
        a.place = Place::Coming(Box::new(Coming { slot, held, ck, from: From::Own(h), mv, t: Instant::now() }));
    }
    Ok(true)
}

/// Makes the session's state the one `a`'s prefill continues (a parked conversation's, a shared prefix, or an empty one).
pub(super) fn begin(b: &mut Backend, a: &mut Active) -> Result<()> {
    let (job, st) = (&a.job, &mut a.st);
    let start = match b.pc.as_mut() {
        Some(pc) => {
            if let Some(park) = b.park.as_mut() {
                // The idle loop may already have tried to stop this lane copy.
                // A failed stop must prevent reactivation until the stream is idle.
                if park.out.is_some() {
                    park.stop_out()?;
                }
                let t = Instant::now();
                st.park = switch(&mut b.s, pc, park, &job.prompt, job.salt)?;
                st.park_ms = t.elapsed().as_secs_f64() * 1e3;
                (st.lanes, st.host) = park.stats();
                st.moves = park.moves;
                st.split_ms = park.split_ms;
                park.bg = job.class == Class::Background;
            }
            let (n, how) = pc.begin(&mut b.s, &job.prompt, job.salt)?;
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

/// KV-3: before a verify that no running request has on the session's own state: what the ended conversation there still lacks is made up
/// now, because the verify writes over the record of it. When that fails the conversation is dropped, and the verify goes on.
pub(super) fn settle_left(b: &mut Backend, run: &[Active]) -> Result<()> {
    if !b.s.lacks() || run.iter().any(|a| matches!(a.place, Place::Here)) {
        return Ok(());
    }
    b.s.settle().or_else(|e| {
        eprintln!("astral: the last updates of an ended conversation failed ({e}); it is dropped");
        if let Some(pc) = b.pc.as_mut() {
            pc.forget();
        }
        b.s.reset()
    })
}

/// KV-3: the running requests' states beside the session's brought up to date ([`Session::settle_slots`]).
pub(super) fn settle_aside(b: &mut Backend, run: &mut [Active]) -> Result<()> {
    let mut of: Vec<&mut StateSlot> = run
        .iter_mut()
        .filter_map(|a| match &mut a.place {
            Place::Aside(k) if k.slot.lacks() => Some(&mut k.slot),
            _ => None,
        })
        .collect();
    b.s.settle_slots(&mut of)
}

/// KV-2: the request `id` ready for a launch or a round: the session on its state, its prefill set up, its rows and the room for its
/// checkpoint there, whatever has to leave for them gone. Its class and whether it is in its prefill; None when it cannot run now or is over.
pub(super) fn prepare(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>, id: u64) -> Option<(Class, bool)> {
    if !activate(b, run, id) {
        return None;
    }
    let i = index(run, id)?;
    if !run[i].opened {
        let mut a = run.remove(i);
        let r = open_turn(b, run, &mut a);
        run.push(a);
        if let Err(e) = r {
            end_turns(b, rx, run, id, Err(e));
            return None;
        }
    }
    let i = index(run, id)?;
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
                return None;
            }
            Err(e) => {
                end_turns(b, rx, run, id, Err(e));
                return None;
            }
        }
    } else if !prefill
        && b.s.rows_ready() < (at + ROWS_AHEAD / 2).min(b.s.capacity as usize)
        && let Err(e) = grow_early(b, run, id, at + ROWS_AHEAD, class)
    {
        end_turns(b, rx, run, id, Err(e));
        return None;
    }
    if prefill && let Err(e) = make_checkpoint_room(b, run, class) {
        end_turns(b, rx, run, id, Err(e));
        return None;
    }
    Some((class, prefill))
}
