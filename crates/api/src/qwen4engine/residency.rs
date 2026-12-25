// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Where the conversations' states are: the session's own, those of the running requests between their turns, parked ones on the device and on
//! the host, shared prefixes, and the moves between them. What to compute, and for whom, is the parent module's.

use super::{
    after_job, drop_turn, finish, hostpark, new_turn, over_already, Active, Backend, Chain, Checkpoint, Class, Context, GpuEvent, Held, HostMove, HostParked, HostStore, Job, JobReceiver, Parked,
    Phase, Prefill, PrefixCache, Session, StateSlot, Stream,
};
use crate::engine::prefix_marks;
use astral_core::{AstralError, Result};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Q4-23: conversations parked on the device ([`Session::park`]), so that a request of one of them (the main session's after a
/// subagent's, or a subagent's after another's) continues it instead of a cold prefill. Q4-24 (`ASTRAL_Q4_HOST_PARK`): and below
/// them a host tier ([`HostTier`]): a conversation that needs to leave the device goes there instead of being dropped.
pub(super) struct Park {
    pub(super) lanes: Vec<Lane>,
    /// Device bytes the parked states may take (`ASTRAL_Q4_PARK`, MiB).
    pub(super) budget: usize,
    /// A conversation is parked when a request would leave at least this many of its tokens (`ASTRAL_Q4_PARK_MIN`, default 8192).
    pub(super) min: usize,
    pub(super) clock: u64,
    /// Q4-24: the version the next parked state takes (each park makes a new one).
    pub(super) ver: u64,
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
    pub(super) pool: Vec<Shared>,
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
    /// KV-2: complete host copies of lanes still on the device, by version, so that such a lane leaves without a copy; and the one
    /// being written between the turns.
    pub(super) copies: Vec<(u64, HostParked)>,
    pub(super) out: Option<Leaving>,
}

/// KV-2: a state on its way to the host.
pub(super) struct Leaving {
    pub(super) what: Goes,
    pub(super) h: HostParked,
    pub(super) mv: HostMove,
}

/// KV-2: what leaves: a copy of the lane of this version, or the running request of this id.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Goes {
    Lane(u64),
    Run(u64),
}

/// Q4-26: a shared prefix: its tokens and their [`prefix_marks`], its state on the host (no prompt-end checkpoint), when it was
/// last stored or used, and how often a request started from it.
pub(super) struct Shared {
    pub(super) tokens: Vec<u32>,
    pub(super) marks: Vec<u64>,
    pub(super) h: HostParked,
    pub(super) at: Instant,
    pub(super) hits: u64,
    /// KV-2: requests its state is on its way to: it stays until then.
    pub(super) pins: usize,
}

/// Q4-26: of `prefixes`, the longest that `prompt` extends (shorter than it), as (tokens, index).
pub(super) fn longest_prefix<'a>(prefixes: impl Iterator<Item = &'a [u32]>, prompt: &[u32]) -> Option<(usize, usize)> {
    prefixes.enumerate().filter(|(_, p)| !p.is_empty() && p.len() < prompt.len() && prompt.starts_with(p)).map(|(i, p)| (p.len(), i)).max()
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

/// Q4-24: where the lane of version `ver` is now, of the lanes' versions.
pub(super) fn place_of(mut vers: impl Iterator<Item = u64>, ver: u64) -> Option<usize> {
    vers.position(|v| v == ver)
}

pub(super) fn lane_gone() -> AstralError {
    AstralError::Invalid("host park: lane gone".into())
}

/// Q4-26: the index of the oldest of `times`.
pub(super) fn oldest(times: impl Iterator<Item = Instant>) -> Option<usize> {
    times.enumerate().min_by_key(|&(_, t)| t).map(|(i, _)| i)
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
    /// Q4-24: the version of the parked state.
    pub(super) ver: u64,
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
    pub(super) state: CopyState,
    pub(super) done: GpuEvent,
}

impl HostCopy {
    /// Waits for its copies.
    pub(super) fn settle(&mut self) -> Result<()> {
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
pub(super) struct CopyState {
    pub(super) ver: u64,
    pub(super) complete: bool,
}

impl CopyState {
    pub(super) fn issued(ver: u64) -> Self {
        Self { ver, complete: false }
    }

    pub(super) fn completed(self) -> Self {
        Self { complete: true, ..self }
    }

    pub(super) fn restorable(self, ver: u64) -> bool {
        self.complete && self.ver == ver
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
    pub(super) fn hit(&self, prompt: &[u32]) -> usize {
        match &self.state {
            Tier::Dev { .. } | Tier::Slot(_) => self.chain.hit_of(prompt),
            Tier::Host(h) => self.chain.hit_with(prompt, h.has_chain_checkpoint()),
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

/// Q4-23 / Q4-24: the lane that goes first when room is needed, of `(index, last use, held tokens)`: a stale one (unused for more
/// than PARK_STALE requests at `clock`) first, then the one holding the fewest tokens (the cheapest to prefill again).
pub(super) fn first_to_go(clock: u64, lanes: impl Iterator<Item = (usize, u64, usize)>) -> Option<usize> {
    lanes.min_by_key(|&(_, used, held)| (clock.saturating_sub(used) <= PARK_STALE, held)).map(|(i, _, _)| i)
}

/// KV-1: rows mapped past what a request needs now, so that its decode seldom stops for a block.
pub(super) const ROWS_AHEAD: usize = 4096;

/// KV-1: a decode round starts with at least this many rows mapped past the boundary (a round, and a forced end of thinking).
pub(super) const ROWS_ROUND: usize = 256;

/// KV-1: whether a conversation is one of those that leave the block pool last: an interactive one that is not stale.
pub(super) fn stays(clock: u64, used: u64, bg: bool) -> bool {
    !bg && clock.saturating_sub(used) <= PARK_STALE
}

/// KV-1: the device-parked conversation that leaves the block pool first, of `(index, last use, background)`: a background or stale
/// one before an interactive one ([`stays`]), then the least recently used.
pub(super) fn first_out(clock: u64, lanes: impl Iterator<Item = (usize, u64, bool)>) -> Option<usize> {
    lanes.min_by_key(|&(_, used, bg)| (stays(clock, used, bg), used)).map(|(i, _, _)| i)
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
            match self.victim(true).map(|i| &self.lanes[i]) {
                None => return Ok(None),
                Some(l) if self.bg && stays(self.clock, l.used, l.bg) => return Ok(None),
                Some(_) => self.demote_one(s)?,
            };
        }
    }

    /// Device bytes of the parked states (those let go of whose copies have not ended too).
    pub(super) fn bytes(&self) -> usize {
        self.lanes.iter().map(Lane::bytes).sum::<usize>() + self.retiring.iter().map(|(p, _)| p.bytes()).sum::<usize>()
    }

    /// Q4-24: lanes on the device and their bytes; lanes on the host, host bytes in use and taken.
    pub(super) fn stats(&self) -> ((usize, usize), (usize, usize, usize)) {
        let dev = self.lanes.iter().filter(|l| l.on_device()).count();
        let host = self.host.as_ref().map_or((0, 0, 0), |h| (self.lanes.len() - dev, h.hs.used(), h.hs.allocated()));
        ((dev, self.bytes()), host)
    }

    pub(super) fn victim(&self, on_device: bool) -> Option<usize> {
        if self.pooled && on_device {
            return first_out(self.clock, self.lanes.iter().enumerate().filter(|(_, l)| l.on_device()).map(|(i, l)| (i, l.used, l.bg)));
        }
        first_to_go(self.clock, self.lanes.iter().enumerate().filter(|(_, l)| l.on_device() == on_device).map(|(i, l)| (i, l.used, l.chain.held())))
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
    pub(super) fn stop_out(&mut self) -> Result<()> {
        if let (Some(mut o), Some(ht)) = (self.out.take(), self.host.as_mut()) {
            // On an error its host memory is kept: a copy may still write it.
            o.mv.stop(&ht.copy)?;
            o.h.release(&mut ht.hs);
        }
        Ok(())
    }

    /// KV-2: gives back the copies of lanes that run again or are gone.
    pub(super) fn sweep(&mut self) -> Result<()> {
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

    pub(super) fn copied(&self, l: &Lane) -> bool {
        self.copies.iter().any(|c| c.0 == l.ver)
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

    /// Device-parked lane `i` off the device, as [`Park::demote_one`].
    pub(super) fn demote(&mut self, s: &Session, i: usize) -> Result<bool> {
        let t = Instant::now();
        // By version from here: making room on the host drops other lanes, which moves this one's place.
        let ver = self.lanes[i].ver;
        let moved = self.move_to_host(s, i);
        self.split_ms.0 += t.elapsed().as_secs_f64() * 1e3;
        if moved? {
            self.moves.0 += 1;
        } else {
            let i = place_of(self.lanes.iter().map(|l| l.ver), ver).ok_or_else(lane_gone)?;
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
    pub(super) fn move_to_host(&mut self, s: &Session, i: usize) -> Result<bool> {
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
        let i = place_of(self.lanes.iter().map(|l| l.ver), ver).ok_or_else(lane_gone)?;
        let lane = &mut self.lanes[i];
        drop(lane.chain.take_checkpoint());
        if let Tier::Slot(sl) = std::mem::replace(&mut lane.state, Tier::Host(h)) {
            s.release_state(sl)?;
        }
        Ok(true)
    }

    /// Q4-24: a host copy of device-parked lane `i`, made now (returns once done); host-parked lanes are dropped while the host tier
    /// has no room for it. None when it still has none.
    pub(super) fn copy_now(&mut self, s: &Session, mut i: usize) -> Result<Option<HostParked>> {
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
    pub(super) fn park_direct(&mut self, s: &mut Session, chain: &Chain) -> Result<Option<HostParked>> {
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
    pub(super) fn discard(&mut self, j: usize) {
        let l = self.lanes.remove(j);
        self.release(l.state);
    }

    /// Q4-26: drops the least recently used shared prefix; false when there is none.
    pub(super) fn drop_shared(&mut self) -> bool {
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
    pub(super) fn store(&mut self, s: &mut Session, prefix: &[u32]) -> Result<bool> {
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
    pub(super) fn tidy(&mut self) {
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
pub(super) fn switch(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, prompt: &[u32]) -> Result<&'static str> {
    park.clock += 1;
    park.moves = (0, 0);
    park.split_ms = (0.0, 0.0);
    park.upkeep(true);
    let here = pc.hit(prompt);
    let best = park.lanes.iter().enumerate().map(|(i, l)| (l.hit(prompt), i)).filter(|&(h, _)| h > here).max();
    // Q4-26: a shared prefix the prompt extends, when it skips more than the session's state and the parked conversations would.
    // Kept by its tokens: making room below may drop shared prefixes, which moves or removes it ([`shared_back`] looks it up again).
    let shared = longest_prefix(park.pool.iter().map(|e| e.tokens.as_slice()), prompt).filter(|&(h, _)| h > here && best.is_none_or(|(b, _)| h > b)).map(|(_, i)| {
        let e = &mut park.pool[i];
        e.at = Instant::now();
        e.tokens.clone()
    });
    let best = if shared.is_some() { None } else { best };
    let held = pc.parkable(s);
    let lose = held.map_or(0, |n| n.saturating_sub(here));
    let keep = held.is_some() && lose >= park.min && (best.is_some() || shared.is_some() || here < park.min);
    if best.is_none() && shared.is_none() && !keep {
        return Ok("");
    }
    let target = best.map(|(_, i)| park.lanes.remove(i));
    if park.pooled {
        return switch_pool(s, pc, park, held.filter(|_| keep), target, shared);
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
    } else if let Some(tokens) = shared {
        drop(pc.take_chain()?);
        if !shared_back(s, pc, park, tokens)? {
            return Ok("unpark-failed");
        }
        did = if did.is_empty() { "pool" } else { "switched-pool" };
    }
    Ok(did)
}

/// KV-1 (`ASTRAL_Q4_KVPOOL`): [`switch`] once it knows what to do, with states in the block pool: `keep` (its tokens) parks the
/// session's conversation where it is; then the session runs on `target`'s state, on the shared prefix `shared`, or on an empty one.
/// Only a conversation coming from or going to the host is copied.
pub(super) fn switch_pool(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, keep: Option<usize>, target: Option<Lane>, shared: Option<Vec<u32>>) -> Result<&'static str> {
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
    } else if let Some(tokens) = shared {
        if !shared_back(s, pc, park, tokens)? {
            return Ok("unpark-failed");
        }
        did = if did.is_empty() { "pool" } else { "switched-pool" };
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

/// Q4-26 / KV-1: a copy of the shared prefix `tokens` (it stays in the pool) into the session's state; the conversation continues from its
/// end. False when that failed, as [`lane_back`]. Making room may drop shared prefixes, the least recently used first: this one is marked
/// used before, and looked up again after.
pub(super) fn shared_back(s: &mut Session, pc: &mut PrefixCache, park: &mut Park, tokens: Vec<u32>) -> Result<bool> {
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

/// KV-2: what it is filled from: a conversation of its own, or a shared prefix (pinned meanwhile), by its tokens.
pub(super) enum From {
    Own(HostParked),
    Shared(Vec<u32>),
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
pub(super) fn came_from(park: Option<&mut Park>, from: From) -> Option<HostParked> {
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

/// KV-2: the session runs on `slot` and `held` from here. What it ran on waits aside when it is a running request's; a finished
/// conversation's is parked where it is when a later request can continue it.
pub(super) fn enter(b: &mut Backend, run: &mut [Active], mut slot: StateSlot, mut held: Held) -> Result<()> {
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
pub(super) fn firm(park: &Park, run: &[Active], class: Class) -> Option<usize> {
    let stay = |l: &Lane| l.on_device() && stays(park.clock, l.used, l.bg);
    let idle = class != Class::Interactive && !run.iter().any(|a| a.job.class == Class::Interactive);
    park.lanes.iter().enumerate().filter(|(_, l)| idle && stay(l)).max_by_key(|(_, l)| l.used).map(|(i, _)| i)
}

/// KV-2: the parked conversation on the device that leaves first, short of the [`firm`] one; with `copied` of those with a complete host
/// copy, which leave without one being made.
pub(super) fn spare_lane(park: &Park, run: &[Active], class: Class, copied: bool) -> Option<usize> {
    let last = firm(park, run, class);
    let of = park.lanes.iter().enumerate().filter(|&(i, l)| l.on_device() && Some(i) != last && park.copied(l) == copied);
    first_out(park.clock, of.map(|(i, l)| (i, l.used, l.bg)))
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

/// KV-2: pool bytes a request of the class can get now: the free ones and those of what [`space`] would move for it, except that a new
/// background request moves no running one and not the [`firm`] conversation; less what the running ones on the device still take: rows
/// to grow by, and the checkpoint of one that has none yet (it is made in the prefill). With `copied`, of the parked ones only those
/// with a host copy; without the one at `own`.
pub(super) fn room(b: &Backend, run: &[Active], class: Class, copied: bool, own: Option<usize>) -> usize {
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
pub(super) fn enough(b: &Backend, run: &[Active], class: Class, need: usize, prompt: &[u32]) -> bool {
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
pub(super) fn admit(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>) {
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
pub(super) fn begin_beside(b: &mut Backend, run: &mut [Active], a: &mut Active) -> Result<()> {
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
    while b.s.pool_bytes().0 < b.s.pool_fixed().0 && space(b, run, class)? {}
    Ok(Some(sl))
}

/// KV-2: `a` gets a state filled from the host between the others' turns ([`move_along`]); its first turn sets up its prefill.
pub(super) fn come(b: &mut Backend, run: &mut [Active], a: &mut Active, from: From, held: Held, t: Instant) -> Result<()> {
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
pub(super) fn open_turn(b: &mut Backend, run: &mut [Active], a: &mut Active) -> Result<()> {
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
pub(super) fn go_out(b: &mut Backend, run: &mut [Active], budget: usize) -> Result<()> {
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
pub(super) fn move_along(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>, ms: f64) {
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
pub(super) fn arrive(b: &mut Backend, run: &mut [Active], id: u64) -> Result<()> {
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
pub(super) fn write_ahead(b: &mut Backend, run: &[Active]) -> Result<()> {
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
pub(super) fn leave(b: &mut Backend, run: &mut [Active], id: u64) -> Result<bool> {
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
pub(super) fn grow_early(b: &mut Backend, run: &mut [Active], id: u64, rows: usize, class: Class) -> Result<()> {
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
        if !alone && !enough(b, run, class, b.s.pool_need(pos + 2 * ROWS_AHEAD), &[]) {
            return;
        }
        if let Err(e) = resume(b, run, id) {
            end_turns(b, rx, run, id, Err(e));
        }
    }
}

/// KV-2: the request `id`, on the host, gets a state again; its copies run between the others' turns.
pub(super) fn resume(b: &mut Backend, run: &mut [Active], id: u64) -> Result<()> {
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
