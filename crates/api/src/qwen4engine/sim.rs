// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The conversations' states without a GPU: [`residency`] and the prefix cache compiled a second time against a session whose K / V rows and
//! recurrent state are the tokens they were computed from, and driven by random requests. A state that goes on from another conversation's
//! rows, a copy that reads or writes memory given away meanwhile, a block or an extent lost: each ends the test.

use super::shelf;
use super::{Stats, Turns};
use crate::engine::{Class, Job, JobCandidate};
use astral_core::{AstralError, Result};
use astral_model::qwen4::hostpark::{Arena, Extent, ALIGN};
use astral_model::qwen4::session::{RunId, Runs};
use prefix::{Chain, Held, PrefixCache};
use residency::{admit, back_from_host, begin, end_turns, move_along, prepare, reap_failed_copies, runs, settle_aside, settle_left, write_ahead, HostTier, Park, Place, Tier};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[allow(dead_code, clippy::duplicate_mod)]
#[path = "residency.rs"]
mod residency;

#[allow(dead_code)]
#[path = "../../../model/src/qwen4/session/prefix.rs"]
mod prefix;

mod park_tests;
mod room_tests;
mod start_tests;

fn bad(m: String) -> AstralError {
    AstralError::Invalid(m)
}

/// Rows of a pool block, and its bytes.
const ROWS: usize = 1024;
const BLOCK: usize = 1 << 20;
/// Blocks of a state's fixed part and of a checkpoint.
const FIXED: usize = 2;
const CK: usize = 1;
const CHUNK: usize = 16 * BLOCK;
const CAPACITY: u32 = 24 * ROWS as u32;
/// What a row holds whose block went back.
const GARBAGE: u32 = u32::MAX;

struct Context;

#[derive(Default)]
struct Stream {
    mark: bool,
    out: bool,
    back: bool,
}

thread_local! {
    static PARTIAL_COPY: Cell<bool> = const { Cell::new(false) };
    static SLOT_WAIT_ERROR: Cell<bool> = const { Cell::new(false) };
    static BACK_WAIT_ERROR: Cell<bool> = const { Cell::new(false) };
    static SWAP_ERROR: Cell<bool> = const { Cell::new(false) };
    static MARK_WAIT_FAILURES: Cell<u32> = const { Cell::new(0) };
}

impl Stream {
    fn new(_: &Arc<Context>) -> Result<Self> {
        Ok(Stream { mark: true, out: false, back: false })
    }
    fn synchronize(&self) -> Result<()> {
        if self.out && SLOT_WAIT_ERROR.get() {
            return Err(bad("slot stream wait failed on purpose".into()));
        }
        if self.back && BACK_WAIT_ERROR.get() {
            return Err(bad("back stream wait failed on purpose".into()));
        }
        if self.mark && MARK_WAIT_FAILURES.get() > 0 {
            MARK_WAIT_FAILURES.set(MARK_WAIT_FAILURES.get() - 1);
            return Err(bad("mark stream wait failed on purpose".into()));
        }
        Ok(())
    }
    fn wait_event(&self, _: &Event) -> Result<()> {
        Ok(())
    }
}

struct Event;
type GpuEvent = Event;

impl Event {
    fn new_untimed(_: &Arc<Context>) -> Result<Self> {
        Ok(Event)
    }
    fn record(&self, _: &Stream) -> Result<()> {
        Ok(())
    }
    fn query(&self) -> Result<bool> {
        Ok(true)
    }
    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}

/// A mark's block: what a checkpoint copied into it was computed from.
struct PinnedBuffer<T> {
    rec: Vec<u32>,
    len: usize,
    _of: std::marker::PhantomData<T>,
}

impl<T> PinnedBuffer<T> {
    fn zeroed(_: &Arc<Context>, len: usize) -> Result<Self> {
        Ok(Self { rec: Vec::new(), len, _of: std::marker::PhantomData })
    }
    fn len(&self) -> usize {
        self.len
    }
}

/// Blocks of the pool, given back when dropped.
struct Blocks {
    free: Rc<Cell<usize>>,
    n: usize,
}

impl Blocks {
    fn none(free: &Rc<Cell<usize>>) -> Self {
        Blocks { free: free.clone(), n: 0 }
    }
    fn resize(&mut self, n: usize) -> bool {
        if n > self.n && n - self.n > self.free.get() {
            return false;
        }
        self.free.set(self.free.get() + self.n - n);
        self.n = n;
        true
    }
}

impl Drop for Blocks {
    fn drop(&mut self) {
        self.free.set(self.free.get() + self.n);
    }
}

struct Checkpoint {
    pos: u32,
    run: RunId,
    rec: Vec<u32>,
    _mem: Blocks,
}

impl Checkpoint {
    fn floats(&self) -> usize {
        64
    }
}

struct HostCheckpoint {
    pos: u32,
    tail: bool,
    end: bool,
    run: RunId,
    buf: PinnedBuffer<f32>,
    ple_history: Vec<i64>,
}

/// One conversation's state: the token of each K / V row, and the tokens its recurrent state has seen.
struct StateSlot {
    kv: Vec<u32>,
    rec: Vec<u32>,
    pos: u32,
    run: RunId,
    rows: Blocks,
    fixed: Blocks,
    /// Recurrent updates it still lacks: the verify that recorded them, which the next one writes over.
    lacks: Option<u64>,
    /// Changes with every write and when its memory goes: a copy under way compares it.
    stamp: Rc<Cell<u64>>,
    /// Being filled from the host: whether that is done.
    filling: Option<Rc<Cell<bool>>>,
    _alive: Rc<()>,
}

impl StateSlot {
    fn pos(&self) -> u32 {
        self.pos
    }
    fn lacks(&self) -> bool {
        self.lacks.is_some()
    }
    fn bytes(&self) -> usize {
        (self.rows.n + self.fixed.n) * BLOCK
    }
    fn settle(&mut self, nth: u64) {
        assert!(self.lacks.take().is_none_or(|n| n == nth), "updates written over before the state had them");
    }
    fn touch(&self) {
        self.stamp.set(self.stamp.get() + 1);
    }

    fn reserve(&mut self, rows: usize) -> bool {
        let n = rows.min(CAPACITY as usize).div_ceil(ROWS);
        n <= self.rows.n || self.rows.resize(n)
    }

    fn trim(&mut self, rows: usize) {
        let n = rows.div_ceil(ROWS);
        if n < self.rows.n {
            self.rows.resize(n);
            self.kv.iter_mut().skip(n * ROWS).for_each(|t| *t = GARBAGE);
            self.touch();
        }
    }

    fn check(&self) {
        assert_eq!(self.rec.len(), self.pos as usize, "the recurrent state is not at the boundary");
        assert!(self.kv[..self.pos as usize] == self.rec[..], "K / V rows of another conversation below {}", self.pos);
    }

    fn launch(&mut self, t: &[u32]) {
        assert!(self.filling.is_none(), "a launch on a state still being filled");
        assert!(self.pos as usize + t.len() <= self.rows.n * ROWS, "a launch past the mapped rows");
        self.check();
        self.kv.truncate(self.pos as usize);
        self.kv.extend(t);
        self.rec.extend(t);
        self.pos += t.len() as u32;
        self.touch();
    }
}

impl Drop for StateSlot {
    fn drop(&mut self) {
        self.touch();
    }
}

struct HostCk {
    pos: u32,
    run: RunId,
    rec: Vec<u32>,
}

struct HostParked {
    kv: Vec<u32>,
    ck: HostCk,
    chain: Option<HostCk>,
    parts: Vec<Extent>,
}

impl HostParked {
    fn pos(&self) -> u32 {
        self.ck.pos
    }
    fn own_chain(&self) -> Option<&HostCk> {
        self.chain.as_ref().filter(|c| c.run.is(self.ck.run))
    }
    fn has_chain_checkpoint(&self) -> bool {
        self.own_chain().is_some()
    }
    fn into_extents(self) -> Vec<Extent> {
        self.parts
    }
    fn release(self, hs: &mut HostStore) {
        for e in self.parts {
            hs.free(e);
        }
    }
}

struct HostStore {
    arena: Arena<()>,
    growing: bool,
}

impl HostStore {
    fn alloc(&mut self, grow: bool) -> Option<Extent> {
        self.arena.alloc(BLOCK, &mut || grow.then_some(()))
    }
    fn free(&mut self, e: Extent) {
        assert!(self.arena.free(e, Instant::now()), "{e:?} given back twice");
    }
    fn grow_ahead(&mut self, want: usize, spawn: bool) -> bool {
        let added = std::mem::take(&mut self.growing) && self.arena.add((), Instant::now());
        self.growing = spawn && self.arena.allocated() - self.arena.used() < want && self.arena.reserve();
        added
    }
    fn growing(&self) -> bool {
        self.growing
    }
    fn allocated(&self) -> usize {
        self.arena.allocated()
    }
    fn used(&self) -> usize {
        self.arena.used()
    }
    fn release_idle(&mut self, after: Duration, keep: usize) -> usize {
        self.arena.release_idle(Instant::now(), after, keep)
    }
}

/// A copy under way: neither end may change or go before it ended or was stopped.
struct HostMove {
    left: usize,
    parts: Vec<Extent>,
    stamp: (Rc<Cell<u64>>, u64),
    done: Rc<Cell<bool>>,
    faults: Faults,
}

impl HostMove {
    fn pump(&mut self, hs: &mut HostStore, _: &Stream, budget: usize) -> Result<bool> {
        self.faults.hit("a copy")?;
        if self.done.get() {
            return Ok(true);
        }
        assert_eq!(self.stamp.0.get(), self.stamp.1, "the state changed while it was copied");
        assert!(self.parts.iter().all(|&e| hs.arena.mem(e).is_some()), "a copy with a chunk that went back");
        self.left = self.left.saturating_sub(budget);
        self.done.set(self.left == 0);
        Ok(false)
    }
    fn flush(&mut self, hs: &mut HostStore, st: &Stream) -> Result<()> {
        while !self.pump(hs, st, usize::MAX)? {}
        Ok(())
    }
    fn stop(&mut self, st: &Stream) -> Result<()> {
        self.left = 0;
        st.synchronize()
    }
}

/// Fails one call in so many (0: none).
#[derive(Clone)]
struct Faults {
    one_in: u32,
    rng: Rc<Rng>,
    hits: Rc<Cell<usize>>,
}

impl Faults {
    fn hit(&self, what: &str) -> Result<()> {
        if self.one_in > 0 && self.rng.below(self.one_in as usize) == 0 {
            self.hits.set(self.hits.get() + 1);
            return Err(bad(format!("{what} failed on purpose")));
        }
        Ok(())
    }
}

/// States copied beside the session's run only without a KV pool, which these tests always have.
struct Parked;

impl Parked {
    fn bytes(&self) -> usize {
        0
    }
}

struct Session {
    cur: Option<StateSlot>,
    pos: u32,
    run: RunId,
    runs: Runs,
    capacity: u32,
    ctx: Arc<Context>,
    stream: Stream,
    free: Rc<Cell<usize>>,
    total: usize,
    alive: Rc<()>,
    max: usize,
    poisoned: bool,
    faults: Faults,
    /// The last verify, and whether the next launch is part of it.
    nth: u64,
    joined: bool,
}

impl Session {
    fn new(blocks: usize, max: usize, faults: Faults) -> Self {
        let free = Rc::new(Cell::new(blocks));
        let mut s = Session {
            cur: None,
            pos: 0,
            run: RunId::NONE,
            runs: Runs::default(),
            capacity: CAPACITY,
            ctx: Arc::new(Context),
            stream: Stream::default(),
            free,
            total: blocks,
            alive: Rc::new(()),
            max,
            poisoned: false,
            faults,
            nth: 0,
            joined: false,
        };
        s.cur = s.make();
        s.shown();
        s
    }

    fn make(&mut self) -> Option<StateSlot> {
        let mut fixed = Blocks::none(&self.free);
        if Rc::strong_count(&self.alive) > self.max || !fixed.resize(FIXED) {
            return None;
        }
        Some(StateSlot {
            kv: Vec::new(),
            rec: Vec::new(),
            pos: 0,
            run: self.runs.start(),
            rows: Blocks::none(&self.free),
            fixed,
            lacks: None,
            stamp: Rc::default(),
            filling: None,
            _alive: self.alive.clone(),
        })
    }

    fn cur(&self) -> &StateSlot {
        self.cur.as_ref().unwrap()
    }
    fn cur_mut(&mut self) -> &mut StateSlot {
        self.cur.as_mut().unwrap()
    }
    fn settle(&mut self) -> Result<()> {
        let nth = self.nth;
        self.cur_mut().settle(nth);
        Ok(())
    }
    fn lacks(&self) -> bool {
        self.cur().lacks.is_some()
    }
    /// The boundary and the run as fields of the session, where the prefix cache reads them.
    fn shown(&mut self) {
        (self.pos, self.run) = (self.cur().pos, self.cur().run);
    }

    fn usable(&self) -> Result<()> {
        if self.poisoned {
            Err(bad("a session after a failure".into()))
        } else {
            Ok(())
        }
    }
    fn committed(&self) -> u64 {
        u64::from(self.cur().pos)
    }

    fn launch(&mut self, t: &[u32]) -> Result<()> {
        self.usable()?;
        if let Err(e) = self.faults.hit("a launch") {
            self.poisoned = true;
            return Err(e);
        }
        self.settle()?;
        if !std::mem::take(&mut self.joined) {
            self.nth += 1;
        }
        self.cur_mut().launch(t);
        self.shown();
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        let run = self.runs.start();
        let c = self.cur_mut();
        c.trim(0);
        c.touch();
        (c.pos, c.run, c.lacks) = (0, run, None);
        c.rec.clear();
        c.kv.clear();
        self.poisoned = false;
        self.shown();
        Ok(())
    }

    fn pooled_checkpoint(&self) -> Option<Checkpoint> {
        let mut mem = Blocks::none(&self.free);
        mem.resize(CK).then(|| Checkpoint { pos: 0, run: RunId::NONE, rec: Vec::new(), _mem: mem })
    }

    fn checkpoint(&mut self, ck: &mut Option<Checkpoint>) -> Result<()> {
        self.usable()?;
        self.settle()?;
        let c = ck.get_or_insert_with(|| self.pooled_checkpoint().unwrap_or(Checkpoint { pos: 0, run: RunId::NONE, rec: Vec::new(), _mem: Blocks::none(&self.free) }));
        c.rec.clone_from(&self.cur().rec);
        (c.pos, c.run) = (self.cur().pos, self.cur().run);
        Ok(())
    }
    fn checkpoint_on(&mut self, ck: &mut Option<Checkpoint>, _: bool) -> Result<()> {
        self.checkpoint(ck)
    }
    fn checkpoint_to_host(&self, ck: &Checkpoint, h: &mut HostCheckpoint, _: Option<&Stream>) -> Result<()> {
        h.buf.rec.clone_from(&ck.rec);
        (h.pos, h.run) = (ck.pos, ck.run);
        Ok(())
    }
    fn checkpoint_from_host(&self, ck: &mut Checkpoint, h: &HostCheckpoint) -> Result<()> {
        ck.rec.clone_from(&h.buf.rec);
        (ck.pos, ck.run) = (h.pos, h.run);
        Ok(())
    }

    fn rewind(&mut self, ck: &Checkpoint) -> Result<()> {
        self.usable()?;
        if !ck.run.is(self.cur().run) || ck.pos > self.cur().pos {
            return Err(bad("rewind: not this session's run".into()));
        }
        let c = self.cur_mut();
        c.rec.clone_from(&ck.rec);
        (c.pos, c.lacks) = (ck.pos, None);
        c.touch();
        c.check();
        self.shown();
        Ok(())
    }

    fn pool_bytes(&self) -> (usize, usize) {
        (self.free.get() * BLOCK, self.total * BLOCK)
    }
    fn pool_fixed(&self) -> (usize, usize) {
        (CK * BLOCK, FIXED * BLOCK)
    }
    fn pool_need(&self, rows: usize) -> usize {
        (CK + FIXED + rows.min(CAPACITY as usize).div_ceil(ROWS)) * BLOCK
    }
    fn rows_ready(&self) -> usize {
        self.cur().rows.n * ROWS
    }
    fn reserve_rows(&mut self, rows: usize) -> Result<bool> {
        Ok(self.cur_mut().reserve(rows))
    }
    fn reserve_slot_rows(&self, sl: &mut StateSlot, rows: usize) -> Result<bool> {
        Ok(sl.reserve(rows))
    }

    fn fresh_state(&mut self) -> Result<Option<StateSlot>> {
        Ok(self.make())
    }
    fn swap_state(&mut self, sl: StateSlot) -> Result<StateSlot> {
        if SWAP_ERROR.replace(false) {
            return Err(bad("state swap failed on purpose".into()));
        }
        if self.poisoned {
            self.cur_mut().lacks = None;
        }
        self.settle()?;
        let mut old = self.cur.replace(sl).unwrap();
        old.trim(old.pos as usize);
        self.poisoned = false;
        self.shown();
        Ok(old)
    }
    fn exchange_state(&mut self, sl: &mut StateSlot) -> Result<()> {
        self.usable()?;
        std::mem::swap(self.cur.as_mut().unwrap(), sl);
        self.shown();
        Ok(())
    }
    fn release_state(&self, sl: StateSlot) -> Result<()> {
        drop(sl);
        Ok(())
    }
    fn release_copied(&self, sl: StateSlot) -> Result<()> {
        drop(sl);
        Ok(())
    }
    fn settle_slots(&mut self, of: &mut [&mut StateSlot]) -> Result<()> {
        of.iter_mut().for_each(|s| s.settle(self.nth));
        Ok(())
    }

    fn out(&self, sl: &StateSlot, chain: Option<&Checkpoint>, hs: &mut HostStore, grow: bool) -> Result<Option<HostParked>> {
        self.faults.hit("a copy to the host")?;
        assert!(sl.lacks.is_none(), "a copy of a state that still lacks updates");
        assert!(sl.filling.is_none(), "a copy of a state still being filled");
        sl.check();
        let n = FIXED + sl.pos.div_ceil(ROWS as u32) as usize + if chain.is_some() { CK } else { 0 };
        let mut parts = Vec::new();
        for _ in 0..n {
            match hs.alloc(grow) {
                Some(e) => parts.push(e),
                None => {
                    parts.into_iter().for_each(|e| hs.free(e));
                    return Ok(None);
                }
            }
        }
        let ck = |c: &Checkpoint| HostCk { pos: c.pos, run: c.run, rec: c.rec.clone() };
        Ok(Some(HostParked { kv: sl.kv[..sl.pos as usize].to_vec(), ck: HostCk { pos: sl.pos, run: sl.run, rec: sl.rec.clone() }, chain: chain.map(ck), parts }))
    }

    fn slot_to_host(&self, sl: &StateSlot, chain: Option<&Checkpoint>, hs: &mut HostStore, _: &Stream, grow: bool) -> Result<Option<HostParked>> {
        self.out(sl, chain, hs, grow)
    }
    fn park_running(&self, sl: &StateSlot, chain: Option<&Checkpoint>, hs: &mut HostStore, copy: &Stream, pending: &mut Vec<Extent>) -> Result<Option<HostParked>> {
        if PARTIAL_COPY.replace(false) {
            let e = hs.alloc(true).unwrap();
            if let Err(err) = copy.synchronize() {
                pending.push(e);
                return Err(err);
            }
            hs.free(e);
            return Ok(None);
        }
        let Some(h) = self.out(sl, chain, hs, true)? else { return Ok(None) };
        if let Err(err) = copy.synchronize() {
            *pending = h.into_extents();
            return Err(err);
        }
        Ok(Some(h))
    }
    fn park_host_direct(&mut self, chain: Option<&Checkpoint>, hs: &mut HostStore) -> Result<Option<HostParked>> {
        self.usable()?;
        self.settle()?;
        self.out(self.cur(), chain, hs, true)
    }
    fn mv(&self, sl: &StateSlot, h: &HostParked) -> HostMove {
        HostMove { left: h.parts.len() * BLOCK, parts: h.parts.clone(), stamp: (sl.stamp.clone(), sl.stamp.get()), done: Rc::default(), faults: self.faults.clone() }
    }
    fn slot_to_host_later(&self, sl: &StateSlot, chain: Option<&Checkpoint>, hs: &mut HostStore, _: &Stream) -> Result<Option<(HostParked, HostMove)>> {
        Ok(self.out(sl, chain, hs, false)?.map(|h| {
            let mv = self.mv(sl, &h);
            (h, mv)
        }))
    }
    fn slot_from_host_later(&self, sl: &StateSlot, h: &HostParked) -> Result<Option<(HostMove, Option<Checkpoint>)>> {
        self.faults.hit("a copy from the host")?;
        assert!(h.pos() as usize <= sl.rows.n * ROWS, "a state from the host past the mapped rows");
        let ck = match h.own_chain() {
            Some(_) => match self.pooled_checkpoint() {
                Some(c) => Some(c),
                None => return Ok(None),
            },
            None => None,
        };
        Ok(Some((self.mv(sl, h), ck)))
    }
    fn slot_arrived(&mut self, sl: &mut StateSlot, h: &HostParked, ck: &mut Option<Checkpoint>) -> Result<()> {
        sl.kv.clone_from(&h.kv);
        sl.rec.clone_from(&h.ck.rec);
        (sl.pos, sl.run) = (h.ck.pos, self.runs.start());
        sl.check();
        if let (Some(k), Some(c)) = (ck.as_mut(), h.own_chain()) {
            k.rec.clone_from(&c.rec);
            (k.pos, k.run) = (c.pos, sl.run);
        }
        Ok(())
    }
    fn unpark_host(&mut self, h: &HostParked, hs: &HostStore, chain: &mut Option<Checkpoint>) -> Result<()> {
        self.faults.hit("a restore from the host")?;
        assert!(h.parts.iter().all(|&e| hs.arena.mem(e).is_some()), "a restore from a chunk that went back");
        assert!(h.pos() as usize <= self.rows_ready(), "a restore past the mapped rows");
        let run = self.runs.start();
        let c = self.cur_mut();
        c.kv.clone_from(&h.kv);
        c.rec.clone_from(&h.ck.rec);
        (c.pos, c.run, c.lacks) = (h.ck.pos, run, None);
        c.touch();
        c.check();
        self.shown();
        if let Some(k) = h.own_chain() {
            let mut n = self.pooled_checkpoint().unwrap_or(Checkpoint { pos: 0, run, rec: Vec::new(), _mem: Blocks::none(&self.free) });
            n.rec.clone_from(&k.rec);
            (n.pos, n.run) = (k.pos, run);
            *chain = Some(n);
        }
        Ok(())
    }

    fn park_bytes(&self, _: usize) -> usize {
        0
    }
    fn device_free(&self) -> Result<usize> {
        Ok(0)
    }
    fn park(&mut self) -> Result<Parked> {
        unreachable!("a copied state with a KV pool")
    }
    fn unpark(&mut self, _: &Parked, _: Option<&mut Checkpoint>) -> Result<()> {
        unreachable!("a copied state with a KV pool")
    }
    fn park_to_host(&self, _: &Parked, _: Option<&Checkpoint>, _: &mut HostStore, _: &Stream, _: bool) -> Result<Option<HostParked>> {
        unreachable!("a copied state with a KV pool")
    }
}

mod hostpark {
    thread_local!(pub static AVAILABLE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) });
    pub fn mem_available() -> Option<usize> {
        Some(AVAILABLE.get())
    }
}

struct Backend {
    s: Session,
    pc: Option<PrefixCache>,
    park: Option<Park>,
    turns: Option<Turns>,
    ended: Vec<Ended>,
    how: Vec<(&'static str, usize)>,
}

/// A request that is over: its prompt and answer, how many of the prompt's tokens it did not compute, and for whom.
struct Ended {
    said: Vec<u32>,
    reused: usize,
    salt: u64,
    /// Which one it was to start.
    id: u64,
    result: std::result::Result<&'static str, String>,
}

struct Active {
    job: Job,
    st: Stats,
    ph: Phase,
    began: bool,
    id: u64,
    place: Place,
    vt: f64,
    since: Option<Instant>,
    opened: bool,
}

enum Phase {
    Prefill(Prefill),
    Decode,
}

struct Prefill {
    at: usize,
    stops: Vec<usize>,
}

impl Prefill {
    fn new(park: Option<&Park>, job: &Job, start: usize) -> Self {
        let min = park.map_or(0, |p| p.pool_min);
        Prefill { at: start, stops: residency::spaced(job.anchors.iter().copied().filter(|&a| a < job.prompt.len()), min) }
    }
}

struct JobReceiver(RefCell<VecDeque<Job>>, Cell<u64>);

impl JobReceiver {
    fn new() -> Self {
        Self(RefCell::default(), Cell::new(0))
    }

    fn put_back(&self, job: Job) {
        self.0.borrow_mut().push_front(job);
    }

    fn try_recv(&self, fits: impl Fn(&Job) -> bool) -> Option<Job> {
        let mut q = self.0.borrow_mut();
        let i = q.iter().position(fits)?;
        q.remove(i)
    }

    fn try_recv_admit(&self, mut ok: impl FnMut(&JobCandidate) -> bool) -> Option<Job> {
        let cands: Vec<JobCandidate> = {
            let mut q = self.0.borrow_mut();
            q.retain(|j| !j.cancelled_in_queue());
            q.iter_mut()
                .map(|j| {
                    if j.id == 0 {
                        let id = self.1.get() + 1;
                        self.1.set(id);
                        j.id = id;
                    }
                    JobCandidate::from_job(j)
                })
                .collect()
        };
        for cand in &cands {
            if !ok(cand) {
                continue;
            }
            let mut q = self.0.borrow_mut();
            if let Some(pos) = q.iter().position(|j| j.id == cand.id) {
                if q[pos].cancelled_in_queue() {
                    q.remove(pos);
                    continue;
                }
                return q.remove(pos);
            }
        }
        None
    }
}

fn new_turn(b: &mut Backend, run: &[Active], job: Job) -> Active {
    let t = b.turns.as_mut().unwrap();
    t.ids += 1;
    let (id, vt) = (t.ids, residency::level(run, job.class));
    Active { job, st: Stats::default(), ph: Phase::Prefill(Prefill { at: 0, stops: Vec::new() }), began: false, id, place: Place::Here, vt, since: None, opened: true }
}

fn over_already(_: &Backend, _: &Job) -> bool {
    false
}

fn finish(b: &mut Backend, a: &mut Active, result: Result<&'static str>) {
    if let Some(pc) = b.pc.as_mut() {
        match &result {
            Ok(f) if *f != "cancelled" => pc.finished(&b.s, &a.job.prompt, &a.st.tokens),
            _ => pc.forget(),
        }
    }
    b.how.push((a.st.park, a.st.suspends.0));
    let said = a.job.prompt.iter().chain(&a.st.tokens).copied().collect();
    b.ended.push(Ended { said, reused: a.st.reused, salt: a.job.salt, id: a.id, result: result.map_err(|e| e.to_string()) });
}

fn drop_turn(b: &mut Backend, a: Active, result: Result<&'static str>) {
    b.ended.push(Ended { said: a.job.prompt.to_vec(), reused: 0, salt: a.job.salt, id: a.id, result: result.map_err(|e| e.to_string()) });
}

fn after_job(b: &mut Backend, _: &JobReceiver) {
    if let Some(p) = b.park.as_mut() {
        p.upkeep(false);
        p.tidy();
    }
}

/// xorshift64*: the same run for the same seed.
struct Rng(Cell<u64>);

impl Rng {
    fn next(&self) -> u64 {
        let mut x = self.0.get();
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0.set(x);
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&self, n: usize) -> usize {
        (self.next() >> 33) as usize % n
    }
    fn tokens(&self, n: usize) -> Vec<u32> {
        (0..n).map(|_| self.below(50_000) as u32).collect()
    }
}

#[derive(Default, Debug)]
struct Seen {
    requests: usize,
    merged: usize,
    /// Shared rounds without a request on the session's own state.
    without: usize,
    reused: usize,
    /// How they started ([`Stats::park`]), and how often one gave way to the host.
    how: std::collections::BTreeMap<&'static str, usize>,
    suspended: usize,
    failed: usize,
    why: std::collections::BTreeMap<String, usize>,
    faults: usize,
}

struct World {
    b: Backend,
    rx: JobReceiver,
    run: Vec<Active>,
    rng: Rc<Rng>,
    seen: Seen,
}

impl World {
    fn new(seed: u64, one_in: u32) -> Self {
        let rng = Rc::new(Rng(Cell::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)));
        let faults = Faults { one_in, rng: rng.clone(), hits: Rc::default() };
        let blocks = 36 + rng.below(40);
        // As the engine takes them: at least two states more than requests at once.
        let most = 2 + rng.below(3);
        let mut s = Session::new(blocks, most + 2 + rng.below(3), faults);
        let mut pc = PrefixCache::with_marks(4096, 2048).with_tails(rng.below(3)).with_end(256 * rng.below(3)).with_cap(true);
        pc.reserve(&mut s, 3 + rng.below(6)).unwrap();
        let host = HostTier {
            hs: HostStore { arena: Arena::new((1 + rng.below(8)) * CHUNK, CHUNK.next_multiple_of(ALIGN)), growing: false },
            copy: Stream { mark: false, out: true, back: false },
            back: Stream { mark: false, out: false, back: true },
            ctx: s.ctx.clone(),
            idle: Duration::from_secs(if rng.below(3) == 0 { 0 } else { 600 }),
            ttl: Duration::from_secs(7200),
            press: 1 << 30,
            ahead: false,
        };
        let park = Park {
            lanes: Default::default(),
            budget: blocks * BLOCK,
            min: 512,
            clock: 0,
            host: Some(host),
            moves: (0, 0),
            split_ms: (0.0, 0.0),
            retiring: Vec::new(),
            pool: Default::default(),
            pool_max: rng.below(4),
            pool_min: 1024,
            pool_first: true,
            pooled: true,
            bg: false,
            copies: Vec::new(),
            out: None,
            quarantined: Vec::new(),
            quarantined_back: Vec::new(),
        };
        let turns = Turns { max: most, share: 0.8, vt: [0.0; 2], ids: 0, short: Cell::new(false), at_once: false, pace: 1 + rng.below(4), last: None, merge: 0, side: 1 };
        let b = Backend { s, pc: Some(pc), park: Some(park), turns: Some(turns), ended: Vec::new(), how: Vec::new() };
        World { b, rx: JobReceiver::new(), run: Vec::new(), rng, seen: Seen::default() }
    }

    /// A request: a conversation that ended goes on (or an earlier turn of it is asked again), or a new one of one of three clients.
    fn ask(&mut self, clients: &[Vec<u32>]) {
        let r = self.rng.clone();
        let old = (!self.b.ended.is_empty() && r.below(3) > 0).then(|| &self.b.ended[self.b.ended.len() - 1 - r.below(self.b.ended.len().min(8))]).map(|e| (e.said.clone(), e.salt));
        let (mut prompt, anchors, salt) = match old {
            Some((mut p, salt)) if p.len() < 14 * ROWS => {
                if r.below(4) == 0 {
                    p.truncate(1 + r.below(p.len()));
                }
                // Now and then someone else has the same conversation.
                (p, Vec::new(), if r.below(6) == 0 { 1 - salt } else { salt })
            }
            _ => {
                let c = &clients[r.below(clients.len())];
                (c.clone(), vec![c.len()], r.below(2) as u64)
            }
        };
        prompt.extend(r.tokens(1 + r.below(if r.below(4) == 0 { 6000 } else { 600 })));
        let mut job = Job::new_for_test(prompt);
        job.class = if r.below(2) == 0 { Class::Interactive } else { Class::Background };
        job.anchors = anchors;
        job.salt = salt;
        job.max_tokens = 1 + r.below(if r.below(3) == 0 { 5000 } else { 400 });
        self.seen.requests += 1;
        self.rx.0.borrow_mut().push_back(job);
    }

    /// One launch or round of `a`, on the session's state.
    fn advance(b: &mut Backend, a: &mut Active, rng: &Rng) -> Result<Option<&'static str>> {
        let len = a.job.prompt.len();
        if let Phase::Prefill(p) = &mut a.ph {
            assert_eq!(p.at as u64, b.s.committed(), "a prefill that does not go on where its state is");
            assert!(b.s.cur().rec[..] == a.job.prompt[..p.at], "a prefill on another conversation's state");
            let (pc, park) = (b.pc.as_mut().unwrap(), b.park.as_mut().unwrap());
            let stop = p.stops.iter().copied().find(|&s| s > p.at);
            let end = (p.at + 2048).min(stop.unwrap_or(len));
            b.s.launch(&a.job.prompt[p.at..end])?;
            p.at = end;
            if stop == Some(end) {
                park.store(&mut b.s, &a.job.prompt[..end], a.job.salt)?;
            } else if end < len && rng.below(2) == 0 {
                pc.mark(&mut b.s, &a.job.prompt[..end], false)?;
            }
            if end == len {
                pc.prefilled(&mut b.s, &a.job.prompt)?;
                a.ph = Phase::Decode;
            }
            return Ok(None);
        }
        let at = b.s.committed() as usize;
        let n = (1 + rng.below(200)).min(a.job.max_tokens - a.st.tokens.len());
        if at + n > CAPACITY as usize {
            return Ok(Some("length"));
        }
        let t = rng.tokens(n);
        b.s.launch(&t)?;
        // As a verify leaves it: the next one makes the updates up, unless something needs them before.
        let nth = b.s.nth;
        b.s.cur_mut().lacks = Some(nth);
        a.st.tokens.extend(t);
        Self::whole(a, &b.s.cur().rec);
        Ok((a.st.tokens.len() == a.job.max_tokens).then_some("stop"))
    }

    fn whole(a: &Active, rec: &[u32]) {
        assert!(rec.iter().eq(a.job.prompt.iter().chain(&a.st.tokens)), "a decode on another conversation's state");
    }

    /// The rows of the requests beside the session in a shared round.
    fn beside(b: &Backend, run: &mut [Active], rng: &Rng, seen: &mut Seen) {
        for a in run.iter_mut().filter(|a| matches!(a.ph, Phase::Decode)) {
            let (n, left) = (1 + rng.below(4), a.job.max_tokens - a.st.tokens.len());
            if let Place::Aside(k) = &mut a.place
                && n < left
                && k.slot.pos() as usize + n <= k.slot.rows.n * ROWS
            {
                let t = rng.tokens(n);
                k.slot.launch(&t);
                k.slot.lacks = Some(b.s.nth);
                a.st.tokens.extend(t);
                assert!(k.slot.rec.iter().eq(a.job.prompt.iter().chain(&a.st.tokens)), "a shared round on another conversation's state");
                seen.merged += 1;
            }
        }
    }

    /// Every request went on only from tokens that an earlier one of its own salt had said.
    fn apart(&self) {
        let of = &self.b.ended;
        for e in of.iter().filter(|e| e.reused > 0) {
            let known = of.iter().any(|o| o.id < e.id && o.salt == e.salt && o.said.starts_with(&e.said[..e.reused]));
            assert!(known, "{} tokens reused that only others said", e.reused);
        }
    }

    /// The engine's loop (`serve_turns`), once.
    fn turn(&mut self) {
        let World { b, rx, run, rng, seen } = self;
        if run.is_empty() {
            b.park.as_mut().unwrap().stop_out().unwrap();
            reap_failed_copies(b);
            let Some(job) = rx.try_recv(|_| true) else { return };
            let mut a = new_turn(b, run, job);
            match begin(b, &mut a) {
                Ok(()) => run.push(a),
                Err(e) => {
                    finish(b, &mut a, Err(e));
                    after_job(b, rx);
                    return;
                }
            }
        }
        while let Some(id) = run.iter().find(|a| a.job.cancel.load(Ordering::Relaxed)).map(|a| a.id) {
            end_turns(b, rx, run, id, Ok("cancelled"));
        }
        back_from_host(b, rx, run);
        admit(b, rx, run);
        let ids: Vec<u64> = run.iter().filter(|a| runs(a)).map(|a| a.id).collect();
        if ids.is_empty() {
            move_along(b, rx, run, f64::INFINITY);
            return;
        }
        // Now and then the ones beside the session share a round without a request of its own there.
        if rng.below(4) == 0 && !run.iter().any(|a| matches!(a.place, Place::Here)) {
            settle_left(b, run).and_then(|()| settle_aside(b, run)).unwrap();
            b.s.nth += 1;
            Self::beside(b, run, rng, seen);
            seen.without += 1;
            return;
        }
        let id = ids[rng.below(ids.len())];
        if let Some((_, prefill)) = prepare(b, rx, run, id) {
            let r = settle_aside(b, run);
            // Now and then the others that decode share the round: their states are written beside the session's.
            if !prefill && r.is_ok() && rng.below(3) == 0 {
                b.s.settle().unwrap();
                (b.s.nth, b.s.joined) = (b.s.nth + 1, true);
                Self::beside(b, run, rng, seen);
            }
            let a = run.iter_mut().find(|a| a.id == id).unwrap();
            assert!(matches!(a.place, Place::Here));
            let r = r.and_then(|()| Self::advance(b, a, rng));
            b.s.joined = false;
            match r {
                Ok(None) => {}
                Ok(Some(f)) => end_turns(b, rx, run, id, Ok(f)),
                Err(e) => end_turns(b, rx, run, id, Err(e)),
            }
        }
        move_along(b, rx, run, 8.0);
        let _ = write_ahead(b, run);
    }

    /// What holds between any two turns.
    fn check(&self) {
        let p = self.b.park.as_ref().unwrap();
        assert!(self.run.iter().filter(|a| matches!(a.place, Place::Here)).count() <= 1, "two requests on the session's state");
        let mut states = 1;
        let mut held = 0;
        let mut host = |h: &HostParked| held += h.parts.len() * BLOCK;
        for l in p.lanes.values() {
            match &l.state {
                Tier::Slot(sl) => {
                    states += 1;
                    assert!(sl.lacks.is_none(), "a parked state that lacks updates");
                    sl.check();
                }
                Tier::Host(h) => host(h),
                Tier::Dev { .. } => unreachable!(),
            }
        }
        for a in &self.run {
            match &a.place {
                Place::Here | Place::CopyFailed => {}
                Place::Aside(k) | Place::Leaving(k) => {
                    states += 1;
                    k.slot.check();
                }
                Place::Coming(c) => {
                    states += 1;
                    if let residency::From::Own(h) = &c.from {
                        host(h);
                    }
                }
                Place::Host(h) => host(&h.0),
            }
        }
        p.pool.values().for_each(|e| host(&e.h));
        for (k, h) in &p.copies {
            host(h);
            // A copy may outlive its lane for a while; it is never another one's.
            if let Some(Tier::Slot(sl)) = p.lanes.get(*k).map(|l| &l.state) {
                assert!(h.ck.rec == sl.rec, "a host copy of another conversation");
            }
        }
        p.out.iter().for_each(|o| host(&o.h));
        for q in &p.quarantined_back {
            states += 1;
            if let residency::From::Own(h) = &q.from {
                host(h);
            }
        }
        for (k, extents) in &p.quarantined {
            states += 1;
            k.slot.check();
            held += extents.len() * BLOCK;
        }
        assert!(p.pool.len() <= p.pool_max, "shared prefix pool over capacity");
        let pins: usize = p.pool.values().map(|e| e.pins).sum();
        let coming = self.run.iter().filter(|a| matches!(&a.place, Place::Coming(c) if matches!(c.from, residency::From::Shared(_)))).count()
            + p.quarantined_back.iter().filter(|q| matches!(q.from, residency::From::Shared(_))).count();
        assert_eq!(pins, coming, "shared prefixes pinned for nobody, or not pinned");
        let used = p.host.as_ref().unwrap().hs.used();
        assert_eq!(held, used, "host memory held, and taken");
        assert_eq!(Rc::strong_count(&self.b.s.alive) - 1, states, "a state lost or held twice");
    }

    fn play(seed: u64, one_in: u32, turns: usize) -> Seen {
        let mut w = World::new(seed, one_in);
        let clients: Vec<_> = (0..3).map(|_| w.rng.tokens(1100 + w.rng.below(3000))).collect();
        for _ in 0..turns {
            if w.rx.0.borrow().len() < 3 && w.rng.below(3) == 0 {
                w.ask(&clients);
            }
            if w.rng.below(60) == 0
                && let Some(a) = w.run.first()
            {
                a.job.cancel.store(true, Ordering::Relaxed);
            }
            hostpark::AVAILABLE.set(if w.rng.below(40) == 0 { 0 } else { usize::MAX });
            w.turn();
            w.check();
        }
        hostpark::AVAILABLE.set(usize::MAX);
        // No more requests: every one ends.
        for _ in 0..20_000 {
            if w.run.is_empty() && w.rx.0.borrow().is_empty() {
                break;
            }
            w.turn();
            w.check();
        }
        assert!(w.run.is_empty(), "requests that never end: {}", w.run.len());
        for e in w.b.ended.iter().filter_map(|e| e.result.as_ref().err()) {
            w.seen.failed += 1;
            *w.seen.why.entry(e.clone()).or_default() += 1;
        }
        for &(how, n) in &w.b.how {
            *w.seen.how.entry(how).or_default() += 1;
            w.seen.suspended += n;
        }
        w.seen.faults = w.b.s.faults.hits.get();
        assert_eq!(w.b.ended.len(), w.seen.requests, "a request without an end");
        w.apart();
        w.seen.reused = w.b.ended.iter().filter(|e| e.reused > 0).count();
        w.seen
    }
}

fn seeds() -> u64 {
    astral_core::settings::var("ASTRAL_SIM_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(60)
}

#[test]
fn random_requests_always_go_on_from_their_own_state() {
    let mut all = Seen::default();
    for seed in 1..=seeds() {
        let s = std::panic::catch_unwind(|| World::play(seed, 0, 1500)).unwrap_or_else(|_| panic!("seed {seed}"));
        all.requests += s.requests;
        all.merged += s.merged;
        all.without += s.without;
        all.reused += s.reused;
        all.failed += s.failed;
        all.suspended += s.suspended;
        s.why.into_iter().for_each(|(k, n)| *all.why.entry(k).or_default() += n);
        s.how.into_iter().for_each(|(k, n)| *all.how.entry(k).or_default() += n);
    }
    eprintln!("{all:?}");
    assert!(all.requests > 1000 && all.merged > 1000 && all.without > 20 && all.suspended > 10);
    // Only a host tier too small for the others may turn a request away.
    assert!(all.why.keys().all(|w| w.ends_with("the KV pool has no room for the request")) && all.failed * 100 < all.requests, "{:?}", all.why);
}

#[test]
fn failures_anywhere_leave_the_other_conversations_whole() {
    let mut all = Seen::default();
    // Seed 62 found host memory kept for ever when a copy failed while the session's state was left for a conversation on the host.
    for seed in 1..=seeds().max(80) {
        let s = std::panic::catch_unwind(|| World::play(seed, 40, 1500)).unwrap_or_else(|_| panic!("seed {seed}"));
        all.failed += s.failed;
        all.faults += s.faults;
    }
    eprintln!("{all:?}");
    assert!(all.faults > 100);
}

#[test]
fn pinned_prefix_keeps_its_only_slot_and_host_budget() {
    let mut w = World::new(5, 0);
    let p = w.b.park.as_mut().unwrap();
    p.pool_max = 1;
    let s = &mut w.b.s;
    s.reset().unwrap();
    assert!(s.reserve_rows(2).unwrap());
    s.launch(&[1]).unwrap();
    assert!(p.store(s, &[1], 0).unwrap());
    let key = p.prefixes(0).next().unwrap().0;
    let used = p.host.as_ref().unwrap().hs.used();
    assert_eq!(p.pin(key), Some(1));
    s.launch(&[2]).unwrap();
    assert!(!p.store(s, &[1, 2], 0).unwrap());
    assert_eq!(p.pool.len(), 1);
    assert_eq!(p.host.as_ref().unwrap().hs.used(), used);
    p.unpin(key);
    assert!(p.store(s, &[1, 2], 0).unwrap());
    assert_eq!(p.pool.len(), 1);
    assert_eq!(p.prefixes(0).next().unwrap().1, &[1, 2]);
    assert_eq!(p.host.as_ref().unwrap().hs.used(), used);
}
