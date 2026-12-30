// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Prefix reuse for a serving session (`ASTRAL_INK_PREFIX=<n>`): a request whose prompt starts like the one before goes on
//! from a kept state instead of position 0.
//!
//! A state is kept only at a multiple of `tmax` tokens of a prompt, the last one with a token after it. A prefill from there
//! runs the blocks a cold prefill of the same prompt would run, on the same state, so logits and later tokens are the same
//! bits. Tokens that decode wrote are read again by prefill: their K/V rows came from other kernels.
//!
//! What a point holds, in page-locked host memory: the short-conv state of every slot, the last window of the sliding-window
//! rings (a longer run overwrites it) and the rings of the draft. The full K/V rows below the point stay where they are: later
//! work only writes rows at or after the position it goes on from, and that drops the points above it.

use super::{bad, Session};
use crate::dspark::Spec;
use astral_core::Result;
use astral_gpu::{DeviceBuffer, DeviceCopy, GraphExec, PinnedBuffer, Stream};

/// Points kept without a setting.
const DEFAULT_POINTS: usize = 4;

/// Copy graphs kept for one host buffer (3 ring phases, both directions, with room for other block sizes).
const MAX_GRAPHS: usize = 12;

/// The draft whose context a point holds: whether it is the alternative one, and the load epoch.
pub(super) type DraftKey = (bool, u64);

/// `ASTRAL_INK_PREFIX`: points kept; 0 turns reuse off.
fn points_setting() -> usize {
    astral_core::settings::var("ASTRAL_INK_PREFIX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_POINTS)
}

/// What a copy graph does: the rows of the rings (how many, up to which one), the draft, and the direction.
type GraphKey = ((u32, u32), Option<DraftKey>, bool);

struct HostState {
    /// Dropped before the memory they copy to and from.
    graphs: Vec<(GraphKey, GraphExec)>,
    mem: PinnedBuffer<u8>,
}

struct Point {
    pos: u32,
    draft: Option<DraftKey>,
    state: HostState,
}

/// The point the running prefill is to keep.
struct Want {
    pos: u32,
    draft: Option<DraftKey>,
    tokens: Vec<u32>,
}

#[derive(Default)]
pub(super) struct Prefix {
    max: usize,
    salt: u64,
    /// The tokens of the full K/V rows below the last point.
    tokens: Vec<u32>,
    /// Ascending positions.
    points: Vec<Point>,
    spare: Vec<HostState>,
    want: Option<Want>,
}

impl Prefix {
    /// Nothing is reused after this (the host memory stays for the next points).
    pub(super) fn clear(&mut self) {
        self.keep_below(0);
        self.want = None;
    }

    /// Drops the points above `pos`.
    fn keep_below(&mut self, pos: u32) {
        while self.points.last().is_some_and(|p| p.pos > pos) {
            self.spare.extend(self.points.pop().map(|p| p.state));
        }
        self.tokens.truncate(self.points.last().map_or(0, |p| p.pos as usize));
    }
}

/// Tokens `a` and `b` share at the start.
fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The last multiple of `tmax` with a token of the prompt after it.
fn last_boundary(prompt: usize, tmax: usize) -> usize {
    prompt.saturating_sub(1) / tmax * tmax
}

/// The point to give up for a new one at `new`, above all of `at` (ascending, not empty): the first point (what conversations
/// share) stays when there are more, then the one whose neighbours are closest together goes.
fn evict(at: &[u32], new: u32) -> usize {
    (1..at.len()).min_by_key(|&i| at.get(i + 1).copied().unwrap_or(new) - at[i - 1]).unwrap_or(0)
}

/// The rows of positions `[pos - n, pos)` in a ring of `rows`: `(first row, rows)`, two runs when they wrap.
fn ring_runs(pos: usize, n: usize, rows: usize) -> [(usize, usize); 2] {
    let n = n.min(pos).min(rows);
    let from = (pos - n) % rows;
    let first = n.min(rows - from);
    [(from, first), (0, n - first)]
}

/// Copies device ranges to or from consecutive host bytes.
struct Mover<'a> {
    st: &'a Stream,
    host: &'a mut PinnedBuffer<u8>,
    at: usize,
    save: bool,
}

impl Mover<'_> {
    fn go<T: DeviceCopy>(&mut self, dev: &mut DeviceBuffer<T>, off: usize, len: usize) -> Result<()> {
        if self.save {
            dev.copy_range_to_host_async(off, len, self.host, self.at, self.st)?;
        } else {
            dev.copy_range_from_host_async(off, self.host, self.at, len, self.st)?;
        }
        self.at += len * size_of::<T>();
        Ok(())
    }
}

impl Session {
    /// Points kept for prefix reuse from now on (0: every request starts at position 0). The engine takes
    /// `ASTRAL_INK_PREFIX` ([`Session::enable_prefix`]); a session has none until then.
    pub fn set_prefix_points(&mut self, n: usize) {
        self.prefix.clear();
        self.prefix.spare.clear();
        self.prefix.max = n;
    }

    /// [`Session::set_prefix_points`] with the value of `ASTRAL_INK_PREFIX`.
    pub fn enable_prefix(&mut self) {
        self.set_prefix_points(points_setting());
    }

    /// Starts a request instead of [`Session::reset`]: takes the session to the latest kept state of `prompt` and returns its
    /// position, the tokens the caller leaves out of the prefill (0: none kept, the session was reset). With `draft` the
    /// caller goes on with `spec_begin`, else with a prefill that leaves the draft out. `salt` keeps clients apart.
    pub fn begin_request(&mut self, prompt: &[u32], draft: bool, salt: u64) -> Result<usize> {
        if draft {
            self.choose_draft(prompt.len());
        }
        let key = draft.then_some((self.alt_on, self.spec_epoch));
        let last = last_boundary(prompt.len(), self.s.tmax);
        let same = if self.prefix.salt == salt { common(&self.prefix.tokens, prompt).min(last) } else { 0 };
        let at = self.prefix.points.iter().rposition(|p| p.pos as usize <= same && (key.is_none() || p.draft == key));
        let Some(i) = at.filter(|_| self.prefix.max > 0) else {
            self.reset()?;
            self.want_point(prompt, last, key, salt);
            return Ok(0);
        };
        let pos = self.prefix.points[i].pos;
        self.prefix.want = None;
        self.prefix.keep_below(pos);
        let mut p = self.prefix.points.pop().expect("the point found above");
        let moved = self.move_state(&mut p.state, pos, key, false);
        self.prefix.points.push(p);
        if let Err(e) = moved {
            self.prefix.clear();
            return Err(e);
        }
        self.pos = pos;
        self.want_point(prompt, last, key, salt);
        Ok(pos as usize)
    }

    /// Drops the kept states, after an error left the session's state unknown.
    pub fn forget_prefix(&mut self) {
        self.prefix.clear();
    }

    fn want_point(&mut self, prompt: &[u32], last: usize, draft: Option<DraftKey>, salt: u64) {
        self.prefix.salt = salt;
        let kept = self.prefix.points.last().map_or(0, |p| p.pos as usize);
        self.prefix.want = (self.prefix.max > 0 && last > kept).then(|| Want { pos: last as u32, draft, tokens: prompt[..last].to_vec() });
    }

    /// After a prefill block: keeps the state when the request wants this position.
    pub(super) fn keep_point(&mut self, ingest_draft: bool) -> Result<()> {
        let Some(w) = self.prefix.want.take_if(|w| w.pos == self.pos) else { return Ok(()) };
        if w.draft.is_some() != ingest_draft {
            return Ok(());
        }
        let need = self.state_bytes(w.draft);
        if self.prefix.points.len() >= self.prefix.max {
            let at: Vec<u32> = self.prefix.points.iter().map(|p| p.pos).collect();
            let p = self.prefix.points.remove(evict(&at, w.pos));
            self.prefix.spare.push(p.state);
        }
        let mut state = match self.prefix.spare.iter().position(|s| s.mem.len() >= need) {
            Some(i) => self.prefix.spare.swap_remove(i),
            None => {
                self.prefix.spare.clear();
                match PinnedBuffer::<u8>::registered(self.stream.context(), need) {
                    Ok(mem) => HostState { graphs: Vec::new(), mem },
                    // No host memory: the request goes on, and so do the points already kept.
                    Err(e) => {
                        eprintln!("astral: prefix state of {} MiB not kept: {e}", need >> 20);
                        return Ok(());
                    }
                }
            }
        };
        self.move_state(&mut state, w.pos, w.draft, true)?;
        self.prefix.tokens = w.tokens;
        self.prefix.points.push(Point { pos: w.pos, draft: w.draft, state });
        Ok(())
    }

    /// Host bytes of a point.
    fn state_bytes(&mut self, draft: Option<DraftKey>) -> usize {
        let cfg = &self.w.cfg;
        let rings = (0..cfg.n_slots()).filter(|&slot| cfg.kv_rows(slot, self.capacity, self.s.tmax) < self.capacity).count();
        let conv: usize = self.conv.iter().map(DeviceBuffer::bytes).sum();
        let own = conv + rings * 2 * cfg.n_swa as usize * cfg.kv_width() * size_of::<u16>();
        own + if draft.is_some() { self.spec.as_deref_mut().map_or(0, |sp| sp.ring_bufs().iter().map(|b| b.bytes()).sum()) } else { 0 }
    }

    /// Copies the state at `pos` to the host (`save`) or back, as a graph: a run of eager copies would slow later graph
    /// replays (docs/design/engineering-log.md).
    fn move_state(&mut self, host: &mut HostState, pos: u32, draft: Option<DraftKey>, save: bool) -> Result<()> {
        let key = ((pos.min(self.w.cfg.n_swa), pos % self.ring_rows()), draft, save);
        let Session { w, eager_stream: st, kc, vc, conv, s, capacity, spec, .. } = self;
        let HostState { graphs, mem } = host;
        if !graphs.iter().any(|(k, _)| *k == key) {
            let sp = spec.as_deref_mut().filter(|_| draft.is_some());
            let cfg = &w.cfg;
            let (kvw, n) = (cfg.kv_width(), cfg.n_swa as usize);
            let g = st.capture(|st| {
                let mut m = Mover { st, host: mem, at: 0, save };
                for c in conv.iter_mut() {
                    let len = c.len();
                    m.go(c, 0, len)?;
                }
                for slot in 0..cfg.n_slots() {
                    let rows = cfg.kv_rows(slot, *capacity, s.tmax);
                    if rows == *capacity {
                        continue;
                    }
                    for (row, len) in ring_runs(pos as usize, n, rows as usize) {
                        m.go(&mut kc[slot], row * kvw, len * kvw)?;
                        m.go(&mut vc[slot], row * kvw, len * kvw)?;
                    }
                }
                for b in sp.map(Spec::ring_bufs).unwrap_or_default() {
                    let len = b.len();
                    m.go(b, 0, len)?;
                }
                Ok(())
            })?;
            if graphs.len() >= MAX_GRAPHS {
                graphs.clear();
            }
            graphs.push((key, g));
        }
        let (_, g) = graphs.iter().find(|(k, _)| *k == key).ok_or_else(|| bad("prefix: no copy graph".into()))?;
        g.launch(st)?;
        st.synchronize()
    }

    /// Rows of the target's sliding-window rings (the capacity when there are none): positions a multiple of it apart have
    /// the same copy graph.
    fn ring_rows(&self) -> u32 {
        let cfg = &self.w.cfg;
        (0..cfg.n_slots()).map(|slot| cfg.kv_rows(slot, self.capacity, self.s.tmax)).min().unwrap_or(self.capacity).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_leaves_at_least_one_token_to_prefill() {
        assert_eq!([0, 1, 2048, 2049, 4096, 4097, 10_000].map(|n| last_boundary(n, 2048)), [0, 0, 0, 2048, 2048, 4096, 8192]);
        assert_eq!(common(&[1, 2, 3], &[1, 2, 4, 5]), 2);
        assert_eq!(common(&[], &[1]), 0);
        assert_eq!(common(&[1, 2], &[1, 2, 3]), 2);
    }

    #[test]
    fn eviction_keeps_the_first_point_and_the_spread() {
        assert_eq!(evict(&[2048], 4096), 0);
        assert_eq!(evict(&[2048, 8192], 10_240), 1);
        // 30720 lies between close neighbours; 2048 stays though its neighbour is close.
        assert_eq!(evict(&[2048, 4096, 28_672, 30_720], 32_768), 3);
        assert_eq!(evict(&[2048, 4096, 6144, 30_720], 60_000), 1);
    }

    #[test]
    fn ring_runs_cover_the_window_once() {
        // The sizes in use: a ring of 1024 + 2048 rows and blocks of 2048 never wrap.
        assert_eq!(ring_runs(2048, 1024, 3072), [(1024, 1024), (0, 0)]);
        assert_eq!(ring_runs(4096, 1024, 3072), [(0, 1024), (0, 0)]);
        assert_eq!(ring_runs(6144, 1024, 3072), [(2048, 1024), (0, 0)]);
        for (pos, n, rows) in [(512, 1024, 1536), (1536, 1024, 1536), (2048, 1024, 1536), (3500, 1000, 1700), (7, 1024, 3072)] {
            let got: Vec<usize> = ring_runs(pos, n, rows).iter().flat_map(|&(a, l)| a..a + l).collect();
            let want: Vec<usize> = (pos - n.min(pos)..pos).map(|p| p % rows).collect();
            assert_eq!(got, want, "pos {pos} n {n} rows {rows}");
        }
    }
}
