// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! What is known of a conversation's tokens and checkpoints between requests ([`PrefixCache`]), while others run ([`Held`]) and while it is
//! parked ([`Chain`]).

use super::{bad, Checkpoint, Event, HostCheckpoint, PinnedBuffer, RunId, Session, Stream};
use astral_core::Result;

/// Q4-18: what one session keeps between requests to skip a prompt's computed prefix: the tokens its state holds
/// (when known) and the last prompt with the checkpoint taken right after its prefill. A new prompt that extends the
/// held tokens continues from the state; one that extends the last prompt rewinds to its checkpoint (a chat client
/// sends the history again, the assistant's turn re-rendered); any other starts cold. The prefill of the rest runs in
/// other launches than a cold one, so the P1 path's results are close to, not bit-identical with, a cold prefill.
#[derive(Default)]
pub struct PrefixCache {
    /// Whose conversation it is: one of another salt finds nothing of it.
    pub(super) salt: u64,
    pub(super) hist: Option<Vec<u32>>,
    pub(super) ck_prompt: Vec<u32>,
    pub(super) ck: Option<Checkpoint>,
    /// Q4-21 (`ASTRAL_Q4_REUSE_CK=<tokens>`, 0: off): host checkpoints every `every` prompt positions ([`PrefixCache::mark`]),
    /// ascending; `kv` the tokens the session's state chain holds since its last reset (a mark at p is usable for a prompt
    /// that shares kv's first p tokens). A request that leaves the held tokens part-way (a rewritten history, a branch)
    /// rewinds to the last usable mark instead of starting cold.
    every: usize,
    /// The session's launch size: a prefill from an unaligned start takes its marks at start + k * step, so that the split
    /// leaves its launches (and so its results) as they are without marks.
    step: usize,
    pub(super) marks: Vec<HostCheckpoint>,
    pub(super) kv: Vec<u32>,
    /// Q4-21 (`ASTRAL_Q4_REUSE_TAIL=<n>`, 0: off; audit F5): also a host checkpoint at the end of each prompt's prefill (from the
    /// end-of-prompt checkpoint, no second device copy), the newest `tails` kept: a session that grows in small appends takes
    /// no grid marks, and a history edited inside its last turn then rewinds to the previous request's prompt end.
    tails: usize,
    /// Q4-21 (`ASTRAL_Q4_REUSE_END=<tokens>`, 0: off, with marks): also a host mark at the last launch boundary of a prefill
    /// at least `end` tokens before its prompt's end, the newest END_MARKS kept: a reworded ask at the end of a long turn then
    /// rewinds to within a launch of it instead of to the last grid mark.
    end: usize,
    /// Q4-21 (`ASTRAL_Q4_REUSE_END_IN=1`, with REUSE_END): for a prefill of at least `step` tokens the end mark is at exactly
    /// `end` tokens before the prompt's end, inside the last launch (which is split there; P1: the split launches' results are
    /// close to, not bit-identical with, the unsplit one's).
    end_inner: bool,
    /// Q4-21 (`ASTRAL_Q4_REUSE_END_IN_MIN=<tokens>`): the shortest prefill whose end mark goes inside its last launch (at least
    /// `step`): the split costs about one launch, small against a long prefill.
    end_inner_min: usize,
    /// Page-locked blocks of dropped marks, reused by later ones.
    pool: Vec<PinnedBuffer<f32>>,
    /// The stream marks are copied to the host on, beside the prefill ([`PrefixCache::reserve`] makes it), and whether a copy
    /// may still run ([`PrefixCache::settle`]).
    copy: Option<Stream>,
    pending: bool,
    // A failed wait invalidates marks even when their conversation is exchanged out.
    // No block can be reused until a later wait confirms the copy stream is idle.
    epoch: u64,
    marks_epoch: u64,
    retired: Vec<Held>,
    /// Recorded on the session's stream after a mark's device checkpoint; the copy stream waits for it (no host wait).
    ready: Option<Event>,
    /// KV-2: no block is allocated beyond the reserved ones: a mark that finds none free is left out ([`PrefixCache::with_cap`]).
    capped: bool,
}

/// KV-2 (`ASTRAL_Q4_SESSIONS`): what a [`PrefixCache`] knows of one running conversation, kept while another has its turn. Given back
/// through the cache ([`PrefixCache::chain_of`]), which waits for the copies its marks may still be in.
#[derive(Default)]
pub struct Held {
    marks_epoch: u64,
    pub(super) salt: u64,
    pub(super) hist: Option<Vec<u32>>,
    pub(super) ck_prompt: Vec<u32>,
    pub(super) ck: Option<Checkpoint>,
    pub(super) kv: Vec<u32>,
    pub(super) marks: Vec<HostCheckpoint>,
}

impl Held {
    pub fn of(c: Chain) -> Self {
        Held { marks_epoch: 0, salt: c.salt, hist: c.hist, ck_prompt: c.ck_prompt, ck: c.ck, kv: c.kv, marks: Vec::new() }
    }

    /// The prompt-end checkpoint, when it holds one.
    pub fn checkpoint(&self) -> Option<&Checkpoint> {
        self.ck.as_ref()
    }

    /// The prompt-end checkpoint back from the host.
    pub fn put_checkpoint(&mut self, ck: Option<Checkpoint>) {
        self.ck = ck;
    }
}

/// Q4-23 (`ASTRAL_Q4_PARK`): a parked conversation's [`PrefixCache`] part (without marks).
pub struct Chain {
    pub(super) salt: u64,
    pub(super) hist: Option<Vec<u32>>,
    pub(super) ck_prompt: Vec<u32>,
    pub(super) ck: Option<Checkpoint>,
    pub(super) kv: Vec<u32>,
}

/// Prompt tokens a continue (`prompt` extends the held history) or a rewind (it extends the last prompt, `ck` held) skips.
fn prefix_hit(hist: Option<&[u32]>, ck_prompt: &[u32], prompt: &[u32], ck: bool) -> usize {
    match hist {
        Some(h) if !h.is_empty() && h.len() < prompt.len() && prompt.starts_with(h) => h.len(),
        _ if ck && !ck_prompt.is_empty() && ck_prompt.len() < prompt.len() && prompt.starts_with(ck_prompt) => ck_prompt.len(),
        _ => 0,
    }
}

impl Chain {
    /// Q4-26: a shared prefix's chain: its history is the prefix (no prompt-end checkpoint).
    pub fn prefix(tokens: Vec<u32>, salt: u64) -> Self {
        Chain { salt, hist: Some(tokens.clone()), ck_prompt: Vec::new(), ck: None, kv: tokens }
    }

    /// Prompt tokens a continue (`prompt` extends the held history) or a rewind (it extends the last prompt, `ck` held) skips.
    fn hit(&self, prompt: &[u32], salt: u64, ck: bool) -> usize {
        if salt != self.salt {
            return 0;
        }
        prefix_hit(self.hist.as_deref(), &self.ck_prompt, prompt, ck)
    }

    /// [`Chain::hit`] with its own checkpoint.
    pub fn hit_of(&self, prompt: &[u32], salt: u64) -> usize {
        self.hit(prompt, salt, self.ck.is_some())
    }

    /// The tokens the parked state holds.
    pub fn held(&self) -> usize {
        self.hist.as_ref().map_or(0, Vec::len)
    }

    /// The prompt-end checkpoint, to re-validate at [`Session::unpark`].
    pub fn checkpoint_mut(&mut self) -> Option<&mut Checkpoint> {
        self.ck.as_mut()
    }

    /// Device bytes of its checkpoint.
    pub fn bytes(&self) -> usize {
        self.ck.as_ref().map_or(0, |c| 4 * c.floats())
    }

    /// Q4-24: [`Chain::hit`] with or without the rewind to the prompt-end checkpoint (a host-parked conversation holds it on the
    /// host, not here).
    pub fn hit_with(&self, prompt: &[u32], salt: u64, ck: bool) -> usize {
        self.hit(prompt, salt, ck)
    }

    /// Q4-24: the prompt-end checkpoint taken out (its device memory goes with it).
    pub fn take_checkpoint(&mut self) -> Option<Checkpoint> {
        self.ck.take()
    }

    /// Q4-24: the prompt-end checkpoint back (restored from the host).
    pub fn put_checkpoint(&mut self, ck: Option<Checkpoint>) {
        self.ck = ck;
    }

    /// Q4-24: the prompt-end checkpoint, when the chain holds one.
    pub fn checkpoint(&self) -> Option<&Checkpoint> {
        self.ck.as_ref()
    }
}

/// Q4-21 (ASTRAL_Q4_REUSE_END): end marks kept ([`PrefixCache::mark`]).
pub const END_MARKS: usize = 2;

impl Drop for PrefixCache {
    /// A mark's host copy may still run into a block the drop frees.
    fn drop(&mut self) {
        if self.settle().is_err() {
            // The driver still cannot confirm completion. Neither end may be freed.
            std::mem::forget(self.ck.take());
            std::mem::forget(std::mem::take(&mut self.marks));
            std::mem::forget(std::mem::take(&mut self.retired));
        }
    }
}

impl PrefixCache {
    /// Prepares `s` for `prompt` (reset, rewound or left as it is); returns how many of its tokens the state holds
    /// and the path: "continue", "rewind" or "cold" (always when the cache is of another `salt`).
    pub fn begin(&mut self, s: &mut Session, prompt: &[u32], salt: u64) -> Result<(usize, &'static str)> {
        self.settle()?;
        if salt != self.salt {
            self.start_over();
            self.salt = salt;
        }
        if let Some(h) = &self.hist
            && !h.is_empty()
            && h.len() < prompt.len()
            && prompt.starts_with(h)
            && s.committed() == h.len() as u64
            && s.usable().is_ok()
        {
            let n = h.len();
            self.kv = prompt[..n].to_vec();
            self.drop_marks(|p| p <= n);
            return Ok((n, "continue"));
        }
        if let Some(ck) = &self.ck
            && !self.ck_prompt.is_empty()
            && self.ck_prompt.len() < prompt.len()
            && prompt.starts_with(&self.ck_prompt)
            && s.rewind(ck).is_ok()
        {
            let n = self.ck_prompt.len();
            self.hist = Some(self.ck_prompt.clone());
            self.kv = prompt[..n].to_vec();
            self.drop_marks(|p| p <= n);
            return Ok((n, "rewind"));
        }
        // Q4-21 (ASTRAL_Q4_REUSE_CK): the last mark inside the prefix the prompt shares with the held tokens.
        let shared = self.kv.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        if let Some(i) = self.marks.iter().rposition(|m| m.pos as usize <= shared && (m.pos as usize) < prompt.len())
            && let Some(ck) = self.ck.as_mut()
        {
            // The device checkpoint is the staging buffer: the end-of-prompt one it held is gone.
            self.ck_prompt.clear();
            if s.checkpoint_from_host(ck, &self.marks[i]).is_ok() && s.rewind(ck).is_ok() {
                let n = self.marks[i].pos as usize;
                self.drop_marks(|p| p <= n);
                self.kv.truncate(n);
                self.hist = Some(self.kv.clone());
                return Ok((n, "mark"));
            }
        }
        self.start_over();
        s.reset()?;
        Ok((0, "cold"))
    }

    /// Nothing the cache knows holds for the session's next run. The device checkpoint's buffers stay for the next one, but not the
    /// prompt it was taken for: a request parked before its prefill ended would take it along as its own.
    pub(super) fn start_over(&mut self) {
        self.hist = None;
        self.ck_prompt.clear();
        self.drop_marks(|_| false);
        self.kv.clear();
    }

    /// Q4-23 (`ASTRAL_Q4_PARK`): prompt tokens [`PrefixCache::begin`] would skip for `prompt` (continue, rewind or mark).
    pub fn hit(&self, prompt: &[u32], salt: u64) -> usize {
        let marks = (self.marks_epoch == self.epoch).then_some(self.marks.as_slice()).unwrap_or(&[]);
        self.hit_with_mark_positions(prompt, salt, marks.iter().map(|m| m.pos as usize))
    }

    pub(super) fn hit_with_mark_positions(&self, prompt: &[u32], salt: u64, mark_positions: impl IntoIterator<Item = usize>) -> usize {
        if salt != self.salt {
            return 0;
        }
        let mut mark_positions = mark_positions.into_iter().peekable();
        let mark = if mark_positions.peek().is_some() {
            let shared = self.kv.iter().zip(prompt).take_while(|(a, b)| a == b).count();
            mark_positions.filter(|&p| p <= shared && p < prompt.len()).max().unwrap_or(0)
        } else {
            0
        };
        prefix_hit(self.hist.as_deref(), &self.ck_prompt, prompt, self.ck.is_some()).max(mark)
    }

    /// Q4-23: the tokens the session's state holds when they are known and `s` is at their end (a state worth parking).
    pub fn parkable(&self, s: &Session) -> Option<usize> {
        self.hist.as_ref().map(Vec::len).filter(|&n| n > 0 && s.committed() == n as u64)
    }

    /// Q4-23: the conversation's history and prompt-end checkpoint taken out (the marks dropped): the cache starts empty.
    pub fn take_chain(&mut self) -> Result<Chain> {
        self.settle()?;
        self.drop_marks(|_| false);
        let kv = std::mem::take(&mut self.kv);
        Ok(Chain { salt: self.salt, hist: self.hist.take(), ck_prompt: std::mem::take(&mut self.ck_prompt), ck: self.ck.take(), kv })
    }

    /// Q4-23: a parked conversation's history and checkpoint back, after [`Session::unpark`] restored its state.
    pub fn put_chain(&mut self, c: Chain) -> Result<()> {
        self.settle()?;
        self.drop_marks(|_| false);
        self.salt = c.salt;
        self.hist = c.hist;
        self.ck_prompt = c.ck_prompt;
        if c.ck.is_some() {
            self.ck = c.ck;
        }
        self.kv = c.kv;
        Ok(())
    }

    /// KV-2: exchanges what the cache knows of its conversation for `h`. No wait: a mark's host copy may go on.
    pub fn exchange(&mut self, h: &mut Held) {
        std::mem::swap(&mut self.salt, &mut h.salt);
        std::mem::swap(&mut self.hist, &mut h.hist);
        std::mem::swap(&mut self.ck_prompt, &mut h.ck_prompt);
        std::mem::swap(&mut self.ck, &mut h.ck);
        std::mem::swap(&mut self.kv, &mut h.kv);
        std::mem::swap(&mut self.marks, &mut h.marks);
        std::mem::swap(&mut self.marks_epoch, &mut h.marks_epoch);
    }

    /// Before moving a running conversation to the host, give back its marks.
    /// A failed wait leaves the checkpoint and all marks with their original owner.
    pub fn release_marks(&mut self, h: &mut Held) -> Result<()> {
        self.settle()?;
        self.pool.extend(h.marks.drain(..).map(|m| m.buf));
        Ok(())
    }

    /// KV-2: a finished conversation's chain. Keep both ends of an unconfirmed copy alive.
    pub fn chain_of(&mut self, mut h: Held) -> Result<Chain> {
        if let Err(e) = self.release_marks(&mut h) {
            self.retired.push(h);
            return Err(e);
        }
        Ok(Chain { salt: h.salt, hist: h.hist, ck_prompt: h.ck_prompt, ck: h.ck, kv: h.kv })
    }

    /// KV-2: the prompt-end checkpoint of the cache's conversation back from the host.
    pub fn put_checkpoint(&mut self, ck: Option<Checkpoint>) -> Result<()> {
        self.settle()?;
        self.ck = ck;
        Ok(())
    }

    /// KV-2: whether the state `s` runs on can still go back to its last prompt's end (its tokens past it need not be known).
    pub fn rewindable(&self, s: &Session) -> bool {
        !self.ck_prompt.is_empty() && self.ck.as_ref().is_some_and(|c| c.run.is(s.run) && c.pos <= s.pos)
    }

    /// KV-2: whether the device checkpoint exists (the next one is written into it).
    pub fn has_checkpoint(&self) -> bool {
        self.ck.is_some()
    }

    /// KV-2: marks only in the blocks [`PrefixCache::reserve`] allocated: several running conversations share them.
    pub fn with_cap(mut self, on: bool) -> Self {
        self.capped = on;
        self
    }

    /// After `prompt`'s prefill: the checkpoint at its end.
    pub fn prefilled(&mut self, s: &mut Session, prompt: &[u32]) -> Result<()> {
        self.settle()?;
        self.ck_prompt.clear();
        s.checkpoint(&mut self.ck)?;
        self.ck_prompt = prompt.to_vec();
        self.hist = Some(prompt.to_vec());
        self.kv = prompt.to_vec();
        self.tail_mark(s)
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_TAIL): the end-of-prompt checkpoint copied to a host mark on the copy stream (after the device
    /// checkpoint, no host wait); the oldest tail marks beyond `tails` go back to the pool.
    fn tail_mark(&mut self, s: &Session) -> Result<()> {
        if self.tails == 0 || self.copy.is_none() || self.ready.is_none() {
            return Ok(());
        }
        let Some((pos, floats)) = self.ck.as_ref().map(|c| (c.pos, c.floats())) else { return Ok(()) };
        self.drop_marks(|p| p < pos as usize);
        let ntail = self.marks.iter().filter(|m| m.tail).count();
        if ntail >= self.tails {
            let old: Vec<u32> = self.marks.iter().filter(|m| m.tail).take(ntail + 1 - self.tails).map(|m| m.pos).collect();
            self.drop_marks(|p| !old.contains(&(p as u32)));
        }
        if self.capped && self.pool.is_empty() {
            return Ok(());
        }
        let buf = match self.pool.pop() {
            Some(b) if b.len() == floats => b,
            _ => PinnedBuffer::zeroed(&s.ctx, floats)?,
        };
        let mut h = HostCheckpoint { pos, tail: true, end: false, run: RunId::NONE, buf, ple_history: Vec::new() };
        if let (Some(c), Some(e)) = (&self.copy, &self.ready) {
            e.record(&s.stream)?;
            c.wait_event(e)?;
        }
        self.pending = true;
        let r = s.checkpoint_to_host(self.ck.as_ref().ok_or_else(|| bad("tail mark: no checkpoint".into()))?, &mut h, self.copy.as_ref());
        if let Err(e) = r {
            // Even a partially queued copy owns its destination until the stream drains.
            if self.settle().is_err() {
                self.marks.push(h);
            } else {
                self.pool.push(h.buf);
            }
            return Err(e);
        }
        self.marks.push(h);
        Ok(())
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_TAIL): keep a host mark at each of the last `n` prompt ends (needs marks: `every` > 0 and
    /// [`PrefixCache::reserve`]).
    pub fn with_tails(mut self, n: usize) -> Self {
        self.tails = n;
        self
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_END): a host mark at the last launch boundary at least `n` tokens before each prompt's end
    /// ([`PrefixCache::end_point`]; needs marks).
    pub fn with_end(mut self, n: usize) -> Self {
        self.end = n;
        self
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_END_IN): the end mark of a long prefill inside its last launch ([`PrefixCache::end_point`]).
    pub fn with_end_inner(mut self, on: bool) -> Self {
        self.end_inner = on;
        self
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_END_IN_MIN): the shortest prefill whose end mark goes inside its last launch.
    pub fn with_end_inner_min(mut self, n: usize) -> Self {
        self.end_inner_min = n;
        self
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_END): the last launch boundary (start + k * step, k >= 1) of a prefill from `start` of a prompt
    /// of `len` tokens that is at least `end` tokens before `len`; None when off or when there is none.
    pub fn end_point(&self, start: usize, len: usize) -> Option<usize> {
        if self.end == 0 || self.every == 0 {
            return None;
        }
        if self.end_inner && len >= start + self.step.max(self.end_inner_min) {
            // Only the last mark may leave the launch grid: none when a grid point lies at or past it.
            let p = len.checked_sub(self.end)?;
            let after = self.mark_points(start, len).last().is_some_and(|&g| g >= p);
            return ((start + 1..len).contains(&p) && !after).then_some(p);
        }
        let last = len.checked_sub(self.end)?;
        let p = start + last.checked_sub(start)? / self.step * self.step;
        (start + 1..len).contains(&p).then_some(p)
    }

    /// Q4-21: a prefix cache that also keeps host checkpoints every `every` positions (0: none) of a session launching
    /// `step` (tmax) tokens at a time.
    pub fn with_marks(every: usize, step: usize) -> Self {
        let mut pc = Self::default();
        pc.every = every;
        pc.step = step.max(1);
        pc
    }

    /// Q4-21: the positions in (start, len) at which a prefill from `start` of a prompt of `len` tokens stops for a mark: per
    /// multiple of `every` past start, the first launch boundary (start + k * step) at or after it.
    pub fn mark_points(&self, start: usize, len: usize) -> Vec<usize> {
        let mut v: Vec<usize> = Vec::new();
        if self.every == 0 {
            return v;
        }
        let mut m = (start / self.every + 1) * self.every;
        while m < len {
            let p = start + (m - start).div_ceil(self.step) * self.step;
            if p < len && v.last() != Some(&p) {
                v.push(p);
            }
            m += self.every;
        }
        v
    }

    /// Q4-21: a host checkpoint at the committed boundary; `held` is the prompt's first committed() tokens; `end`: the
    /// prefill's end point ([`PrefixCache::end_point`]), of which the newest END_MARKS are kept.
    pub fn mark(&mut self, s: &mut Session, held: &[u32], end: bool) -> Result<()> {
        if s.committed() != held.len() as u64 {
            return Err(bad(format!("mark at {} with {} tokens held", s.committed(), held.len())));
        }
        if self.capped && self.pool.is_empty() {
            return Ok(());
        }
        self.settle()?;
        self.ck_prompt.clear();
        match (&self.copy, &self.ready) {
            (Some(c), Some(e)) => {
                s.checkpoint_on(&mut self.ck, false)?;
                e.record(&s.stream)?;
                c.wait_event(e)?;
            }
            _ => s.checkpoint(&mut self.ck)?,
        }
        let (pos, floats) = self.ck.as_ref().map(|c| (c.pos, c.floats())).ok_or_else(|| bad("mark: no checkpoint".into()))?;
        self.drop_marks(|p| p < pos as usize);
        let buf = match self.pool.pop() {
            Some(b) if b.len() == floats => b,
            _ => PinnedBuffer::zeroed(&s.ctx, floats)?,
        };
        let mut h = HostCheckpoint { pos, tail: false, end, run: RunId::NONE, buf, ple_history: Vec::new() };
        // Q4-21 (audit F6): pending before the copies are queued, and on a failure part-way the queued ones are waited for
        // before the block is freed.
        self.pending = self.copy.is_some();
        let r = s.checkpoint_to_host(self.ck.as_ref().ok_or_else(|| bad("mark: no checkpoint".into()))?, &mut h, self.copy.as_ref());
        if let Err(e) = r {
            // Even a partially queued copy owns its destination until the stream drains.
            if self.settle().is_err() {
                self.marks.push(h);
            } else {
                self.pool.push(h.buf);
            }
            return Err(e);
        }
        self.marks.push(h);
        self.kv = held.to_vec();
        let ends: Vec<u32> = self.marks.iter().filter(|m| m.end).map(|m| m.pos).collect();
        if ends.len() > END_MARKS {
            let old = &ends[..ends.len() - END_MARKS];
            self.drop_marks(|p| !old.contains(&(p as u32)));
        }
        Ok(())
    }

    /// Q4-21: page-locked blocks for `n` marks allocated ahead (after a first checkpoint of `s`, at its current boundary), so
    /// that no request pays for the allocations.
    pub fn reserve(&mut self, s: &mut Session, n: usize) -> Result<()> {
        self.settle()?;
        if self.copy.is_none() {
            self.copy = Some(Stream::new(&s.ctx)?);
            self.ready = Some(Event::new_untimed(&s.ctx)?);
        }
        s.checkpoint(&mut self.ck)?;
        let f = self.ck.as_ref().map_or(0, Checkpoint::floats);
        while self.pool.len() < n {
            self.pool.push(PinnedBuffer::zeroed(&s.ctx, f)?);
        }
        Ok(())
    }

    /// Q4-21: waits for the last mark's host copy (it reads the device checkpoint and writes its block).
    fn settle(&mut self) -> Result<()> {
        if self.pending {
            if let Some(c) = &self.copy
                && let Err(e) = c.synchronize()
            {
                self.epoch = self.epoch.wrapping_add(1);
                return Err(e);
            }
            self.pending = false;
            for h in self.retired.drain(..) {
                self.pool.extend(h.marks.into_iter().map(|m| m.buf));
            }
        }
        if self.marks_epoch != self.epoch {
            self.drop_marks(|_| false);
            self.marks_epoch = self.epoch;
        }
        Ok(())
    }

    /// Q4-21: keeps the marks whose position satisfies `keep`, the others' blocks back to the pool.
    fn drop_marks(&mut self, keep: impl Fn(usize) -> bool) {
        let (kept, gone): (Vec<_>, Vec<_>) = std::mem::take(&mut self.marks).into_iter().partition(|m| keep(m.pos as usize));
        self.marks = kept;
        self.pool.extend(gone.into_iter().map(|m| m.buf));
    }

    /// Q4-21: the marks held and their host bytes.
    pub fn marks(&self) -> (usize, usize) {
        (self.marks.len(), self.marks.iter().map(|m| 4 * m.buf.len() + 8 * m.ple_history.len()).sum())
    }

    /// After a request that ran to its end: `out` is what it generated, in order; the state holds the prompt and the
    /// first `committed() - prompt.len()` of them (otherwise, e.g. a consumed stop token, the held tokens are unknown).
    pub fn finished(&mut self, s: &Session, prompt: &[u32], out: &[u32]) {
        let held = s.committed() as usize;
        self.hist = (held >= prompt.len() && held <= prompt.len() + out.len()).then(|| {
            let mut h = prompt.to_vec();
            h.extend_from_slice(&out[..held - prompt.len()]);
            h
        });
        if let Some(h) = &self.hist {
            self.kv.clone_from(h);
        }
    }

    /// The held tokens are unknown (a cancelled or failed request); the checkpoint stays until the next reset.
    pub fn forget(&mut self) {
        self.hist = None;
    }
}
