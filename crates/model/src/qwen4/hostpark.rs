// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Q4-24 (`ASTRAL_Q4_HOST_PARK=<MiB>`): page-locked host memory for parked conversations. Nothing is taken at start: chunks of
//! [`CHUNK`] bytes come from the driver as parking needs them, up to the budget and while the host keeps the floor of available
//! memory, taken ahead on another thread ([`HostStore::grow_ahead`]) or, when a copy cannot wait, at once ([`HostStore::alloc`]);
//! a chunk empty for a while goes back ([`HostStore::release_idle`]). The extent bookkeeping ([`Arena`]) is independent of CUDA,
//! for the CPU tests.

use astral_core::Result;
use astral_gpu::{Context, PinnedBuffer};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Bytes of one host chunk: the largest extent (a QSA layer's K or V rows at full context, about 106 MB in FP8) fits.
pub const CHUNK: usize = 256 << 20;

/// Extents start and end on host pages.
pub const ALIGN: usize = 4096;

/// A byte range of one chunk. `serial` names the chunk itself: another one taken later in the same place has another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub chunk: usize,
    pub serial: u64,
    pub off: usize,
    pub len: usize,
}

struct Slot<C> {
    mem: C,
    serial: u64,
    /// Free ranges (offset, length), ascending and coalesced.
    free: Vec<(usize, usize)>,
    used: usize,
    empty_since: Option<Instant>,
}

/// First-fit extents over chunks of `size` bytes, at most `max` chunks at a time (those reserved for chunks being taken
/// elsewhere counted).
pub struct Arena<C> {
    slots: Vec<Option<Slot<C>>>,
    max: usize,
    size: usize,
    reserved: usize,
    /// Chunks taken so far.
    serial: u64,
}

impl<C> Arena<C> {
    /// At most `budget / size` chunks (`size` a multiple of [`ALIGN`]).
    pub fn new(budget: usize, size: usize) -> Self {
        assert!(size > 0 && size.is_multiple_of(ALIGN), "chunk size {size} is not a positive multiple of {ALIGN}");
        Self { slots: Vec::new(), max: budget / size, size, reserved: 0, serial: 0 }
    }

    /// Chunks held now.
    pub fn chunks(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Bytes of the chunks held now.
    pub fn allocated(&self) -> usize {
        self.chunks() * self.size
    }

    /// Bytes in extents now.
    pub fn used(&self) -> usize {
        self.slots.iter().flatten().map(|s| s.used).sum()
    }

    /// The most chunks it takes.
    pub fn max_chunks(&self) -> usize {
        self.max
    }

    /// An extent of at least `len` bytes (rounded up to [`ALIGN`]): the first free range that fits, in chunk order; else a new
    /// chunk from `grow` when the budget allows. None: it does not fit (longer than a chunk, or no room and no new chunk).
    pub fn alloc(&mut self, len: usize, grow: &mut dyn FnMut() -> Option<C>) -> Option<Extent> {
        let len = len.max(1).checked_next_multiple_of(ALIGN)?;
        if len > self.size {
            return None;
        }
        for (i, s) in self.slots.iter_mut().enumerate() {
            if let Some(s) = s
                && let Some(off) = take(&mut s.free, len)
            {
                s.used += len;
                s.empty_since = None;
                return Some(Extent { chunk: i, serial: s.serial, off, len });
            }
        }
        if self.chunks() + self.reserved >= self.max {
            return None;
        }
        let mem = grow()?;
        let free = if len < self.size { vec![(len, self.size - len)] } else { Vec::new() };
        let (chunk, serial) = self.hold(mem, free, len, None);
        Some(Extent { chunk, serial, off: 0, len })
    }

    /// A chunk in the first empty place: that and its serial.
    fn hold(&mut self, mem: C, free: Vec<(usize, usize)>, used: usize, empty_since: Option<Instant>) -> (usize, u64) {
        self.serial += 1;
        let slot = Some(Slot { mem, serial: self.serial, free, used, empty_since });
        let i = match self.slots.iter().position(Option::is_none) {
            Some(i) => {
                self.slots[i] = slot;
                i
            }
            None => {
                self.slots.push(slot);
                self.slots.len() - 1
            }
        };
        (i, self.serial)
    }

    /// The chunk `e` lies in, unless it went back.
    fn slot(&self, e: Extent) -> Option<&Slot<C>> {
        self.slots.get(e.chunk)?.as_ref().filter(|s| s.serial == e.serial)
    }

    /// Q4-24: holds one chunk of the budget for a chunk being taken elsewhere, filled by [`Arena::add`] or given back by
    /// [`Arena::unreserve`]; false when the budget has none left.
    pub fn reserve(&mut self) -> bool {
        if self.chunks() + self.reserved >= self.max {
            return false;
        }
        self.reserved += 1;
        true
    }

    pub fn unreserve(&mut self) {
        self.reserved = self.reserved.saturating_sub(1);
    }

    /// Q4-24: the chunk `mem` taken for a reservation ([`Arena::reserve`]; without one, if the budget has room), empty from
    /// `now`; false (and `mem` dropped) when it does not fit the budget.
    pub fn add(&mut self, mem: C, now: Instant) -> bool {
        self.unreserve();
        if self.chunks() + self.reserved >= self.max {
            return false;
        }
        self.hold(mem, vec![(0, self.size)], 0, Some(now));
        true
    }

    /// Gives `e` back; a chunk left empty is marked so from `now`. False, with nothing changed, when `e` is of a chunk that went back or
    /// (in part) free already.
    #[must_use]
    pub fn free(&mut self, e: Extent, now: Instant) -> bool {
        let Some(s) = self.slots.get_mut(e.chunk).and_then(Option::as_mut).filter(|s| s.serial == e.serial) else { return false };
        let i = s.free.partition_point(|&(o, _)| o < e.off);
        if s.free.get(i).is_some_and(|f| f.0 < e.off + e.len) || i > 0 && s.free[i - 1].0 + s.free[i - 1].1 > e.off {
            return false;
        }
        s.free.insert(i, (e.off, e.len));
        if i + 1 < s.free.len() && s.free[i].0 + s.free[i].1 == s.free[i + 1].0 {
            s.free[i].1 += s.free[i + 1].1;
            s.free.remove(i + 1);
        }
        if i > 0 && s.free[i - 1].0 + s.free[i - 1].1 == s.free[i].0 {
            s.free[i - 1].1 += s.free[i].1;
            s.free.remove(i);
        }
        s.used = s.used.saturating_sub(e.len);
        if s.used == 0 {
            s.empty_since = Some(now);
        }
        true
    }

    /// Drops the chunks empty for at least `after` at `now` while at least `keep` free bytes stay held; returns how many.
    pub fn release_idle(&mut self, now: Instant, after: Duration, keep: usize) -> usize {
        let mut free = self.allocated() - self.used();
        let mut n = 0;
        for s in &mut self.slots {
            if free >= keep.saturating_add(self.size) && s.as_ref().is_some_and(|x| x.used == 0 && x.empty_since.is_some_and(|t| now.saturating_duration_since(t) >= after)) {
                *s = None;
                free -= self.size;
                n += 1;
            }
        }
        n
    }

    /// The chunk `e` lies in; None once that chunk went back.
    pub fn mem(&self, e: Extent) -> Option<&C> {
        self.slot(e).map(|s| &s.mem)
    }

    pub fn mem_mut(&mut self, e: Extent) -> Option<&mut C> {
        self.slots.get_mut(e.chunk)?.as_mut().filter(|s| s.serial == e.serial).map(|s| &mut s.mem)
    }
}

/// First fit of `len` in `free`: its offset, the range taken out.
fn take(free: &mut Vec<(usize, usize)>, len: usize) -> Option<usize> {
    let i = free.iter().position(|&(_, l)| l >= len)?;
    let (o, l) = free[i];
    if l == len {
        free.remove(i);
    } else {
        free[i] = (o + len, l - len);
    }
    Some(o)
}

/// The field `key` (e.g. "MemAvailable") of a /proc/meminfo text, in bytes.
pub fn parse_meminfo(meminfo: &str, key: &str) -> Option<usize> {
    let line = meminfo.lines().find(|l| l.strip_prefix(key).is_some_and(|r| r.starts_with(':')))?;
    let kb: usize = line.split_whitespace().nth(1)?.parse().ok()?;
    kb.checked_mul(1024)
}

/// The host's available memory now, page cache counted (None when /proc/meminfo cannot be read).
pub fn mem_available() -> Option<usize> {
    parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?, "MemAvailable")
}

/// The host's free memory now: no page cache counted (None when /proc/meminfo cannot be read).
pub fn mem_free() -> Option<usize> {
    parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?, "MemFree")
}

/// Q4-24: the ranges `(start, end)` of `[0, len)` outside `keep` (`(offset, length)` pairs, in any order, overlapping or not).
pub fn gaps(len: u64, keep: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut k: Vec<(u64, u64)> = keep.iter().map(|&(o, l)| (o.min(len), o.saturating_add(l).min(len))).filter(|(a, b)| a < b).collect();
    k.sort_unstable();
    let mut out = Vec::new();
    let mut at = 0;
    for (a, b) in k {
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < len {
        out.push((at, len));
    }
    out
}

/// Q4-24: drops the page cache of `path` outside `keep` (`(offset, length)` pairs; pages they touch stay); returns the bytes
/// advised.
pub fn drop_file_cache(path: &std::path::Path, keep: &[(u64, u64)]) -> std::io::Result<u64> {
    let f = std::fs::File::open(path)?;
    let mut n = 0;
    for (a, b) in gaps(f.metadata()?.len(), keep) {
        astral_gpu::drop_page_cache(&f, a, b - a)?;
        n += b - a;
    }
    Ok(n)
}

/// Q4-24: a page-locked chunk, while the host keeps `floor` bytes free beside it (free memory only: taking a chunk must not make
/// the kernel evict page cache, the host tables' included).
fn new_chunk(ctx: &Arc<Context>, floor: usize) -> Option<PinnedBuffer<u8>> {
    if mem_free().is_some_and(|m| m < floor.saturating_add(CHUNK)) {
        return None;
    }
    // Registered rather than allocated by the driver: the driver's allocation stalls the worker's CUDA calls meanwhile.
    match PinnedBuffer::<u8>::registered(ctx, CHUNK) {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("astral: host park chunk of {} MiB not allocated ({e})", CHUNK >> 20);
            None
        }
    }
}

fn gone(e: Extent) -> astral_core::AstralError {
    astral_core::AstralError::Invalid(format!("host park: the chunk of {e:?} went back"))
}

/// Q4-24: the page-locked chunks of the host tier, at most `budget` bytes; a new chunk only while the host keeps `floor` bytes
/// free (MemFree) beside it.
pub struct HostStore {
    arena: Arena<PinnedBuffer<u8>>,
    ctx: Arc<Context>,
    floor: usize,
    /// Chunk allocations that failed (driver error or the floor), for the log.
    pub refused: usize,
    /// A chunk being taken on another thread ([`HostStore::grow_ahead`]).
    growing: Option<JoinHandle<Option<PinnedBuffer<u8>>>>,
    /// No chunk is taken ahead before this (after a refusal).
    retry_at: Option<Instant>,
}

impl HostStore {
    pub fn new(ctx: &Arc<Context>, budget: usize, floor: usize) -> Self {
        Self { arena: Arena::new(budget, CHUNK), ctx: ctx.clone(), floor, refused: 0, growing: None, retry_at: None }
    }

    /// See [`Arena::alloc`]; with `grow`, a new chunk is page-locked memory from the driver, taken now (about 0.1-0.3 s for a
    /// chunk, on this thread: [`HostStore::grow_ahead`] takes them on another).
    pub fn alloc(&mut self, len: usize, grow: bool) -> Option<Extent> {
        let (ctx, floor) = (self.ctx.clone(), self.floor);
        let mut refused = false;
        let e = self.arena.alloc(len, &mut || {
            if !grow {
                return None;
            }
            let b = new_chunk(&ctx, floor);
            refused = b.is_none();
            b
        });
        self.refused += usize::from(refused);
        e
    }

    /// Q4-24: chunks taken ahead of need, on another thread (page locking a chunk takes about 0.1-0.3 s, which the engine thread
    /// does not wait for): adds the chunk taken since the last call, if any, then starts taking one more while fewer than `want`
    /// free bytes are held and `spawn` allows (one at a time; after a refusal, not for a minute). Returns whether a chunk was added.
    /// Page locking holds the process's address space: other threads' large allocations wait for it (about 70 ms a chunk), so the
    /// engine starts one only when a request starts, not while the next one may be arriving.
    pub fn grow_ahead(&mut self, want: usize, spawn: bool) -> bool {
        let mut added = false;
        if self.growing.as_ref().is_some_and(JoinHandle::is_finished)
            && let Some(h) = self.growing.take()
        {
            match h.join() {
                Ok(Some(b)) => added = self.arena.add(b, Instant::now()),
                _ => {
                    self.arena.unreserve();
                    self.refused += 1;
                    self.retry_at = Some(Instant::now() + Duration::from_secs(60));
                }
            }
        }
        // The chunk being taken holds its place in the budget meanwhile (an allocation that cannot wait does not take it).
        if spawn && self.growing.is_none() && self.free_bytes() < want && self.retry_at.is_none_or(|t| Instant::now() >= t) && self.arena.reserve() {
            let (ctx, floor) = (self.ctx.clone(), self.floor);
            self.growing = Some(std::thread::spawn(move || new_chunk(&ctx, floor)));
        }
        added
    }

    /// Whether a chunk is being taken ahead.
    pub fn growing(&self) -> bool {
        self.growing.is_some()
    }

    /// Bytes of the chunks held that no extent uses.
    pub fn free_bytes(&self) -> usize {
        self.arena.allocated() - self.arena.used()
    }

    pub fn free(&mut self, e: Extent) {
        if !self.arena.free(e, Instant::now()) {
            debug_assert!(false, "{e:?} given back twice");
            eprintln!("astral: host park: {e:?} was given back already");
        }
    }

    /// See [`Arena::release_idle`].
    pub fn release_idle(&mut self, after: Duration, keep: usize) -> usize {
        self.arena.release_idle(Instant::now(), after, keep)
    }

    pub fn used(&self) -> usize {
        self.arena.used()
    }

    pub fn allocated(&self) -> usize {
        self.arena.allocated()
    }

    pub fn floor(&self) -> usize {
        self.floor
    }

    pub fn mem(&self, e: Extent) -> Result<&PinnedBuffer<u8>> {
        self.arena.mem(e).ok_or_else(|| gone(e))
    }

    pub fn mem_mut(&mut self, e: Extent) -> Result<&mut PinnedBuffer<u8>> {
        self.arena.mem_mut(e).ok_or_else(|| gone(e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grow_ok() -> impl FnMut() -> Option<u32> {
        let mut n = 0;
        move || {
            n += 1;
            Some(n)
        }
    }

    #[test]
    fn takes_chunks_only_when_needed_and_up_to_the_budget() {
        let size = 16 * ALIGN;
        let mut a: Arena<u32> = Arena::new(2 * size + ALIGN, size);
        assert_eq!(a.max_chunks(), 2);
        assert_eq!((a.chunks(), a.allocated(), a.used()), (0, 0, 0));
        let mut g = grow_ok();
        let e1 = a.alloc(1, &mut g).unwrap();
        assert_eq!((e1.chunk, e1.off, e1.len), (0, 0, ALIGN));
        let e2 = a.alloc(10 * ALIGN, &mut g).unwrap();
        assert_eq!((e2.chunk, e2.off), (0, ALIGN));
        assert_eq!(a.chunks(), 1);
        // 5 pages left in chunk 0: a 6-page extent takes chunk 1.
        let e3 = a.alloc(6 * ALIGN, &mut g).unwrap();
        assert_eq!((e3.chunk, e3.off), (1, 0));
        assert_eq!((a.chunks(), a.allocated(), a.used()), (2, 2 * size, 17 * ALIGN));
        // The budget holds 2 chunks: a third is refused, smaller extents still fit.
        assert!(a.alloc(11 * ALIGN, &mut g).is_none());
        assert!(a.alloc(5 * ALIGN, &mut g).is_some());
        // Longer than a chunk never fits.
        assert!(a.alloc(size + 1, &mut g).is_none());
        assert_eq!(*a.mem(e3).unwrap(), 2);
    }

    #[test]
    fn free_coalesces_and_reuses() {
        let size = 8 * ALIGN;
        let mut a: Arena<u32> = Arena::new(size, size);
        let mut g = grow_ok();
        let x: Vec<Extent> = (0..4).map(|_| a.alloc(2 * ALIGN, &mut g).unwrap()).collect();
        assert!(a.alloc(ALIGN, &mut g).is_none());
        let t = Instant::now();
        assert!(a.free(x[1], t));
        assert!(a.free(x[2], t));
        // The two freed neighbours make one 4-page range.
        let y = a.alloc(4 * ALIGN, &mut g).unwrap();
        assert_eq!((y.chunk, y.off), (0, 2 * ALIGN));
        assert!(a.free(x[0], t));
        assert!(a.free(y, t));
        assert!(a.free(x[3], t));
        assert_eq!(a.used(), 0);
        // Given back once only.
        assert!(!a.free(x[0], t) && !a.free(y, t));
        assert_eq!(a.used(), 0);
        assert_eq!(a.alloc(8 * ALIGN, &mut g).unwrap().off, 0);
    }

    #[test]
    fn empty_chunks_go_back_after_the_idle_time() {
        let size = 4 * ALIGN;
        let mut a: Arena<u32> = Arena::new(4 * size, size);
        let mut g = grow_ok();
        let e0 = a.alloc(size, &mut g).unwrap();
        let e1 = a.alloc(size, &mut g).unwrap();
        let t = Instant::now();
        assert!(a.free(e0, t));
        assert_eq!(a.release_idle(t + Duration::from_secs(5), Duration::from_secs(10), 0), 0);
        assert_eq!(a.release_idle(t + Duration::from_secs(10), Duration::from_secs(10), 0), 1);
        assert_eq!(a.chunks(), 1);
        // A chunk in use is never released; a released slot is reused by the next chunk.
        assert_eq!(a.release_idle(t + Duration::from_secs(1000), Duration::ZERO, 0), 0);
        let e2 = a.alloc(size, &mut g).unwrap();
        assert_eq!(e2.chunk, 0);
        // What is left of the chunk that was there names nothing.
        assert!(e2.serial != e0.serial && a.mem(e0).is_none() && a.mem_mut(e0).is_none() && !a.free(e0, t));
        assert_eq!(a.used(), 2 * size);
        assert_eq!(*a.mem(e2).unwrap(), 3);
        // Reusing a chunk clears its empty mark.
        assert!(a.free(e1, t));
        let e3 = a.alloc(ALIGN, &mut g).unwrap();
        assert_eq!(e3.chunk, 1);
        assert_eq!(a.release_idle(t + Duration::from_secs(1000), Duration::ZERO, 0), 0);
    }

    #[test]
    fn a_refused_chunk_leaves_the_arena_as_it_was() {
        let size = 4 * ALIGN;
        let mut a: Arena<u32> = Arena::new(4 * size, size);
        let mut no = || None;
        assert!(a.alloc(ALIGN, &mut no).is_none());
        assert_eq!((a.chunks(), a.used()), (0, 0));
        let mut g = grow_ok();
        assert!(a.alloc(ALIGN, &mut g).is_some());
        assert!(a.alloc(size, &mut no).is_none());
        assert_eq!((a.chunks(), a.used()), (1, ALIGN));
    }

    #[test]
    fn chunks_taken_ahead_hold_extents_and_count_as_empty() {
        let size = 4 * ALIGN;
        let mut a: Arena<u32> = Arena::new(2 * size, size);
        let t = Instant::now();
        assert!(a.add(7, t));
        assert_eq!((a.chunks(), a.used()), (1, 0));
        let mut no = || None;
        // An extent goes into the chunk taken ahead without growing.
        let e = a.alloc(size, &mut no).unwrap();
        assert_eq!((e.chunk, e.off), (0, 0));
        assert!(a.add(8, t));
        // At the budget no chunk is added.
        assert!(!a.add(9, t));
        assert_eq!(a.chunks(), 2);
        // An unused chunk taken ahead goes back after the idle time like any empty one.
        assert_eq!(a.release_idle(t + Duration::from_secs(10), Duration::from_secs(10), 0), 1);
        assert_eq!(a.chunks(), 1);
    }

    #[test]
    fn idle_chunks_stay_while_the_free_bytes_to_keep_need_them() {
        let size = 4 * ALIGN;
        let mut a: Arena<u32> = Arena::new(4 * size, size);
        let t = Instant::now();
        for m in 0..3 {
            assert!(a.add(m, t));
        }
        let mut no = || None;
        let e = a.alloc(ALIGN, &mut no).unwrap();
        // Two empty chunks and 3 free pages in the third: keeping a chunk's worth releases one, keeping more none.
        let later = t + Duration::from_secs(10);
        assert_eq!(a.release_idle(later, Duration::from_secs(10), 2 * size), 0);
        assert_eq!(a.release_idle(later, Duration::from_secs(10), size), 1);
        assert_eq!((a.chunks(), a.allocated() - a.used()), (2, 2 * size - ALIGN));
        assert!(a.free(e, later));
        assert_eq!(a.release_idle(later + Duration::from_secs(10), Duration::from_secs(10), 0), 2);
    }

    #[test]
    fn a_chunk_being_taken_holds_its_place_in_the_budget() {
        let size = 4 * ALIGN;
        let mut a: Arena<u32> = Arena::new(2 * size, size);
        let mut g = grow_ok();
        a.alloc(size, &mut g).unwrap();
        // One chunk left in the budget, reserved for a chunk being taken: an allocation that would grow is refused without
        // taking one, and no second reservation fits.
        assert!(a.reserve());
        let mut called = 0;
        assert!(a
            .alloc(ALIGN, &mut || {
                called += 1;
                Some(9)
            })
            .is_none());
        assert_eq!(called, 0);
        assert!(!a.reserve());
        // The chunk arrives: it fills the reservation and holds the next extent.
        assert!(a.add(7, Instant::now()));
        assert_eq!(a.chunks(), 2);
        assert_eq!(a.alloc(ALIGN, &mut || None).unwrap().chunk, 1);
        // A refused chunk gives its place back.
        let mut b: Arena<u32> = Arena::new(size, size);
        assert!(b.reserve());
        b.unreserve();
        assert!(b.alloc(ALIGN, &mut g).is_some());
        assert!(!b.reserve());
    }

    #[test]
    fn meminfo_fields_are_read_in_bytes() {
        let m = "MemTotal:       65492932 kB\nMemFree:         1000 kB\nMemAvailable:   56014432 kB\n";
        assert_eq!(parse_meminfo(m, "MemAvailable"), Some(56014432 * 1024));
        assert_eq!(parse_meminfo(m, "MemFree"), Some(1000 * 1024));
        // A key is matched whole ("Mem" is no field).
        assert_eq!(parse_meminfo(m, "Mem"), None);
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n", "MemAvailable"), None);
    }

    #[test]
    fn gaps_are_the_ranges_outside_the_kept_ones() {
        assert_eq!(gaps(100, &[]), vec![(0, 100)]);
        // Unordered, overlapping and out-of-file ranges.
        assert_eq!(gaps(100, &[(50, 10), (10, 20), (25, 10), (90, 50)]), vec![(0, 10), (35, 50), (60, 90)]);
        assert_eq!(gaps(100, &[(0, 100)]), vec![]);
        assert_eq!(gaps(100, &[(0, 0), (200, 5)]), vec![(0, 100)]);
    }
}
