// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! What a conversation leaves on the device and in host memory: snapshots, checkpoints, parked states and the pool of K/V rows.

use super::*;

mod inspect;
pub use inspect::{inspect_pool, PoolInput};

/// Copies of the state a launch overwrites in place, taken by [`Session::verify`].
pub(super) struct Snapshot {
    /// Per GDN slot: conv tail, recurrence.
    pub(super) gdn: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    pub(super) ple_conv: Vec<DeviceBuffer<f32>>,
    pub(super) ple_history: Vec<i64>,
    /// L4: snapshot and restore as one chunked copy launch each.
    pub(super) batch: Option<SnapBatch>,
}

/// L4: the chunk lists of [`Qwen4Ops::copy_chunks`] for the snapshot (live to copy) and the restore (copy
/// to live), built for the buffer addresses in `key` and rebuilt when they change.
pub(super) struct SnapBatch {
    pub(super) key: Vec<u64>,
    pub(super) save: DeviceBuffer<u64>,
    pub(super) restore: DeviceBuffer<u64>,
    pub(super) n: u32,
}

/// L4: the (live, copy, bytes) triples of the snapshot in buffer order, flattened, or None when one is not 16-byte aligned.
pub(super) fn snap_pairs(gdn: &[MixState], ple_conv: &[DeviceBuffer<f32>], snap: &Snapshot) -> Option<Vec<u64>> {
    let mut v = Vec::with_capacity(3 * (2 * snap.gdn.len() + snap.ple_conv.len()));
    let mut push = |a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>| {
        let (pa, pb, n) = (a.dptr(), b.dptr(), (a.len() * 4) as u64);
        v.extend([pa, pb, n]);
        pa % 16 == 0 && pb % 16 == 0 && n % 16 == 0 && a.len() == b.len()
    };
    let mut ok = true;
    for (m, (c2, s2)) in gdn.iter().zip(&snap.gdn) {
        let MixState::Gdn { conv, ssm } = m else {
            return None;
        };
        ok &= push(conv, c2);
        ok &= push(ssm, s2);
    }
    for (c, c2) in ple_conv.iter().zip(&snap.ple_conv) {
        ok &= push(c, c2);
    }
    ok.then_some(v)
}

/// L4: the chunk list (64 KiB chunks) of the triples in `key`, from live to copy (`save`) or back.
pub(super) fn snap_chunks(key: &[u64], save: bool) -> Vec<u64> {
    const CH: u64 = 64 << 10;
    let mut d = Vec::new();
    for &[live, copy, n] in key.as_chunks::<3>().0 {
        let (dst, src) = if save { (copy, live) } else { (live, copy) };
        let mut off = 0;
        while off < n {
            let len = (n - off).min(CH);
            d.extend([dst + off, src + off, len / 16]);
            off += len;
        }
    }
    d
}

/// Q4-18: the in-place state at a committed boundary ([`Session::checkpoint`]), kept apart from the verify snapshot:
/// GDN conv tails and recurrences, PLE conv histories and token history, the draft's context ring, and per QSA state the
/// raw indexer keys of the block still open at the boundary (pos % c rows): they live in a ring of tmax + c - 1 rows that
/// a longer run past the boundary overwrites, and the block's key is pooled from them once a later launch completes it.
/// The other QSA rows past the boundary need no copy: they are rewritten before anything reads them, as after a rollback.
pub struct Checkpoint {
    pub(super) pos: u32,
    pub(super) run: RunId,
    pub(super) gdn: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    pub(super) raw_tail: Vec<DeviceBuffer<f32>>,
    pub(super) ple_conv: Vec<DeviceBuffer<f32>>,
    pub(super) ple_history: Vec<i64>,
    pub(super) draft: Vec<DeviceBuffer<f32>>,
}

/// Q4-23 (`ASTRAL_Q4_PARK`): a session's state parked on the device ([`Session::park`]).
pub struct Parked {
    pub(super) ck: Checkpoint,
    pub(super) kv: Vec<QsaKv>,
    pub(super) bkeys: Vec<DeviceBuffer<f32>>,
}

impl Parked {
    /// The boundary it holds.
    pub fn pos(&self) -> u32 {
        self.ck.pos
    }

    /// Device bytes it holds.
    pub fn bytes(&self) -> usize {
        4 * self.ck.floats() + self.kv.iter().map(QsaKv::bytes).sum::<usize>() + self.bkeys.iter().map(DeviceBuffer::bytes).sum::<usize>()
    }
}

/// KV-1 (`ASTRAL_Q4_KVPOOL`): the state of one conversation at a committed boundary, in an address range of its own whose blocks come
/// from the pool all conversations share: every QSA layer's K rows, then its V rows, each region mapped as far as the conversation
/// reaches; then, always mapped while the state is in use, everything of fixed size (FP8 scales, indexer keys, GDN and PLE state,
/// the draft's context ring). The session runs on one of them; another conversation runs by exchanging it for its own
/// ([`Session::swap_state`]), which copies nothing. The graphs captured on its addresses go with it.
pub struct StateSlot {
    pub(super) gdn: Vec<MixState>,
    pub(super) qsa: Vec<MixState>,
    pub(super) ple_conv: Vec<DeviceBuffer<f32>>,
    pub(super) ple_history: Vec<i64>,
    pub(super) ring: (Vec<DeviceBuffer<f32>>, Vec<DeviceBuffer<f32>>),
    pub(super) pos: u32,
    pub(super) txn: StateTxn,
    pub(super) run: RunId,
    pub(super) execs: Vec<((usize, usize, bool), astral_gpu::GraphExec)>,
    pub(super) draft_graph: Option<astral_gpu::GraphExec>,
    /// KV-2: the snapshot's chunk lists for this state's addresses, and a prefill's next rows built ahead.
    snap_batch: Option<SnapBatch>,
    pub(super) staged: Option<Staged>,
    pub(super) unmade: Unmade,
    pub(super) unfed: Unmade,
    pub(super) mem: SlotMem,
}

/// KV-1: a state's address range and the K / V rows mapped in each of its regions.
pub(super) struct SlotMem {
    pub(super) range: Arc<PagedRange>,
    pub(super) rows: usize,
    /// Counted by the pool: how many states exist.
    _alive: Arc<()>,
}

impl StateSlot {
    /// The boundary it holds.
    pub fn pos(&self) -> u32 {
        self.pos
    }

    /// KV-3: whether its recurrent state still lacks the last verify's kept rows ([`Session::settle_slots`]).
    pub fn lacks(&self) -> bool {
        self.unmade.k > 0 || self.unfed.k > 0
    }

    /// KV-3: its K / V rows are mapped up to this one.
    pub fn rows_ready(&self) -> usize {
        self.mem.rows
    }

    /// Device bytes mapped for it.
    pub fn bytes(&self) -> usize {
        self.mem.range.mapped() * self.mem.range.granule()
    }
}

/// KV-1: maps the K / V rows of `m` below `rows` (at most the capacity). False, with nothing changed, when the pool has too few free blocks.
fn map_rows(p: &KvPool, m: &mut SlotMem, rows: usize) -> Result<bool> {
    let layout = &p.layout;
    let rows = rows.min(layout.capacity);
    if rows <= m.rows {
        m.range.ensure_usable()?;
        return Ok(true);
    }
    let (old, new) = (layout.blocks(m.rows), layout.blocks(rows));
    if !m.range.map_spans(layout.spans(old, new))? {
        return Ok(false);
    }
    m.rows = layout.mapped_rows(new);
    Ok(true)
}

fn pool_overflow() -> AstralError {
    bad("block pool size overflow".into())
}

/// K/V elements, bytes per row, full-capacity scales and checkpoint tail for one layer.
struct QsaLengths {
    kv: usize,
    row: usize,
    scales: usize,
    tail: usize,
}

impl QsaLengths {
    fn new(q: &QsaSpec, capacity: usize, fp8: bool) -> Result<Self> {
        let (kvh, hd) = (q.kv_heads as usize, q.head_dim as usize);
        let scales = capacity.checked_mul(kvh).ok_or_else(pool_overflow)?;
        let kv = scales.checked_mul(hd).ok_or_else(pool_overflow)?;
        let row = kvh.checked_mul(hd).and_then(|n| n.checked_mul(if fp8 { 1 } else { 2 })).ok_or_else(pool_overflow)?;
        let tail = (q.compress as usize - 1).checked_mul(q.index_head_dim as usize).ok_or_else(pool_overflow)?;
        Ok(Self { kv, row, scales, tail })
    }
}

/// KV-1: buffer lengths of one state, taken from the live session or its allocation sizes.
struct SlotShape {
    /// Bytes of a K (or V) row of one layer.
    row: usize,
    layers: usize,
    fp8: bool,
    /// K / V elements and scales of one layer at full capacity.
    kv: usize,
    scales: usize,
    raw: usize,
    bkeys: usize,
    gdn: Vec<(usize, usize)>,
    ple: Vec<usize>,
    /// The draft ring's buffers (K, then V) and their length.
    ring: (usize, usize),
}

impl SlotShape {
    /// Lengths (f32) of the fixed-size buffers in carving order.
    fn fixed(&self) -> Vec<usize> {
        let mut v = Vec::new();
        for _ in 0..self.layers {
            if self.fp8 {
                v.extend([self.scales, self.scales]);
            }
            v.extend([self.raw, self.bkeys]);
        }
        v.extend(self.gdn.iter().flat_map(|&(c, s)| [c, s]));
        v.extend(&self.ple);
        v.extend(std::iter::repeat_n(self.ring.1, self.ring.0));
        v
    }

    /// The lengths of [`Checkpoint::parts`], in order. A QSA checkpoint only saves the raw tail.
    fn checkpoint_lens(&self, tail: usize) -> Vec<usize> {
        let mut v: Vec<usize> = self.gdn.iter().flat_map(|&(c, s)| [c, s]).collect();
        v.extend(std::iter::repeat_n(tail, self.layers));
        v.extend(&self.ple);
        v.extend(std::iter::repeat_n(self.ring.1, self.ring.0));
        v
    }
}

/// Immutable page counts shared by admission, mapping and checkpoint allocation.
struct PoolLayout {
    shape: SlotShape,
    capacity: usize,
    granule: usize,
    /// Blocks in one full K or V region. Each layer has two independent regions.
    region: usize,
    fixed_blocks: usize,
    checkpoint_lens: Vec<usize>,
    checkpoint_blocks: usize,
    startup_blocks: usize,
}

impl PoolLayout {
    fn new(shape: SlotShape, capacity: usize, granule: usize, tail: usize) -> Result<Self> {
        if granule == 0 || shape.layers == 0 || shape.row == 0 {
            return Err(bad("the block pool needs a page size and QSA rows".into()));
        }
        let region = capacity.checked_mul(shape.row).ok_or_else(pool_overflow)?.div_ceil(granule);
        let fixed_blocks = carved_bytes(&shape.fixed())?.div_ceil(granule);
        let checkpoint_lens = shape.checkpoint_lens(tail);
        let checkpoint_blocks = carved_bytes(&checkpoint_lens)?.div_ceil(granule);
        // Bound all subsequent per-slot offsets and byte counts, including the second startup checkpoint.
        let startup_blocks =
            region.checked_mul(shape.layers).and_then(|n| n.checked_add(checkpoint_blocks)).and_then(|n| n.checked_mul(2)).and_then(|n| n.checked_add(fixed_blocks)).ok_or_else(pool_overflow)?;
        startup_blocks.checked_mul(granule).ok_or_else(pool_overflow)?;
        Ok(Self { shape, capacity, granule, region, fixed_blocks, checkpoint_lens, checkpoint_blocks, startup_blocks })
    }

    fn blocks(&self, rows: usize) -> usize {
        (rows.min(self.capacity) * self.shape.row).div_ceil(self.granule)
    }

    fn mapped_rows(&self, blocks: usize) -> usize {
        (blocks * self.granule / self.shape.row).min(self.capacity)
    }

    /// The same half-open block interval in every independent K and V region.
    fn spans(&self, start: usize, end: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..2 * self.shape.layers).map(move |r| (r * self.region + start, end - start))
    }

    /// The first fixed block.
    fn fixed_at(&self) -> usize {
        2 * self.shape.layers * self.region
    }

    /// Admission counts one prompt-end checkpoint. Startup reserves room for a second.
    fn need(&self, rows: usize) -> usize {
        (self.fixed_blocks + self.checkpoint_blocks + 2 * self.shape.layers * self.blocks(rows)) * self.granule
    }

    fn check_size(&self, bytes: usize) -> Result<()> {
        let total = bytes / self.granule;
        let full = self.startup_blocks;
        if total < full {
            return Err(bad(format!("a block pool of {total} blocks: one conversation at full context takes {full} of {} bytes", self.granule)));
        }
        Ok(())
    }
}

/// Bytes of f32 buffers of `lens` carved one after another at 256-byte steps.
fn carved_bytes(lens: &[usize]) -> Result<usize> {
    lens.iter().try_fold(0usize, |sum, n| {
        let aligned = n.checked_mul(4).and_then(|b| b.checked_next_multiple_of(256)).ok_or_else(pool_overflow)?;
        sum.checked_add(aligned).ok_or_else(pool_overflow)
    })
}

/// KV-1: the blocks every conversation's state shares.
pub(super) struct KvPool {
    pub(super) blocks: Arc<BlockPool>,
    layout: PoolLayout,
    /// States of no conversation (nothing mapped), kept for their addresses and graphs.
    spare: std::sync::Mutex<Vec<StateSlot>>,
    alive: Arc<()>,
    /// The most states at a time, the session's included.
    pub(super) max: usize,
}

impl Checkpoint {
    /// The boundary it holds.
    pub fn pos(&self) -> u32 {
        self.pos
    }
}

/// Q4-24: one device buffer's first `elems` elements in a host extent.
#[derive(Clone, Copy, Debug)]
pub(super) struct HostPart {
    pub(super) e: Extent,
    pub(super) elems: usize,
}

/// Q4-24: a [`Checkpoint`] in host extents, its parts in [`Checkpoint::parts`] order.
pub(super) struct HostCk {
    pub(super) pos: u32,
    pub(super) run: RunId,
    pub(super) ple_history: Vec<i64>,
    pub(super) parts: Vec<HostPart>,
}

/// Q4-24 (`ASTRAL_Q4_HOST_PARK`): a parked state in page-locked host memory ([`Session::park_to_host`],
/// [`Session::park_host_direct`]) with its conversation's prompt-end checkpoint; back by [`Session::unpark_host`], bit for bit.
pub struct HostParked {
    pub(super) ck: HostCk,
    /// Per QSA layer: the K and V rows below the boundary (and with FP8 their scales).
    pub(super) kv: Vec<Vec<HostPart>>,
    pub(super) bkeys: Vec<HostPart>,
    pub(super) chain: Option<HostCk>,
}

impl HostParked {
    /// The boundary it holds.
    pub fn pos(&self) -> u32 {
        self.ck.pos
    }

    /// Whether it holds the conversation's prompt-end checkpoint.
    pub fn has_chain_checkpoint(&self) -> bool {
        self.own_chain().is_some()
    }

    /// The prompt-end checkpoint, when it is of the parked run: one of another run has other K / V rows below it, and must not
    /// become valid with this state.
    fn own_chain(&self) -> Option<&HostCk> {
        self.chain.as_ref().filter(|c| c.run.is(self.ck.run))
    }

    /// Host bytes it holds.
    pub fn bytes(&self) -> usize {
        self.parts().map(|p| p.e.len).sum()
    }

    pub(super) fn parts(&self) -> impl Iterator<Item = &HostPart> {
        self.ck.parts.iter().chain(self.kv.iter().flatten()).chain(&self.bkeys).chain(self.chain.iter().flat_map(|c| &c.parts))
    }

    /// Retain the destinations of a failed transfer without exposing a restorable state.
    /// They may be returned to the store only after the stream has drained.
    pub fn into_extents(self) -> Vec<Extent> {
        self.parts().map(|p| p.e).collect()
    }

    /// Its extents back to `hs` (once every copy into or out of them has completed).
    pub fn release(self, hs: &mut HostStore) {
        for p in self.parts() {
            hs.free(p.e);
        }
    }
}

/// Q4-24: device buffers copied into new host extents on one stream; [`ToHost::undo`] gives them back.
pub(super) struct ToHost<'a> {
    pub(super) hs: &'a mut HostStore,
    pub(super) st: &'a Stream,
    pub(super) got: Vec<HostPart>,
    /// Whether a new host chunk may be taken now ([`HostStore::alloc`]).
    grow: bool,
    /// KV-2: the copies are listed here instead of queued ([`HostMove`]).
    later: Option<VecDeque<Piece>>,
}

/// KV-2: one copy between a paged range and a host chunk, not queued yet.
pub(super) struct Piece {
    pub(super) range: Arc<PagedRange>,
    pub(super) at: usize,
    pub(super) e: Extent,
    /// In the chunk.
    pub(super) off: usize,
    pub(super) bytes: usize,
}

/// KV-2: the largest single copy of a [`HostMove`]: a round's own small uploads and reads wait for the one under way. Measured beside
/// decode: at 8 MiB a round, 64 KiB pieces cost a round 1-2%, 2 MiB ones 2-3%.
pub(super) const PIECE: usize = 64 << 10;

/// The copy of elements `from .. from + elems` of `b` to or from byte `to` of extent `e`, in pieces.
pub(super) fn pieces<T: DeviceCopy>(v: &mut VecDeque<Piece>, b: &DeviceBuffer<T>, from: usize, elems: usize, e: Extent, to: usize) -> Result<()> {
    let (range, base) = b.paged().ok_or_else(|| bad("a background copy of a buffer outside the block pool".into()))?;
    let (w, total) = (size_of::<T>(), elems * size_of::<T>());
    if from + elems > b.len() || to + total > e.len {
        return Err(bad("a background copy past its buffer".into()));
    }
    let mut o = 0;
    while o < total {
        let bytes = PIECE.min(total - o);
        v.push_back(Piece { range: range.clone(), at: base + from * w + o, e, off: e.off + to + o, bytes });
        o += bytes;
    }
    Ok(())
}

/// KV-2: a state on its way to or from the host while others run: copies queued a few at a time ([`HostMove::pump`]). Neither end is
/// freed, unmapped or written before it finished or was stopped.
pub struct HostMove {
    list: VecDeque<Piece>,
    to_host: bool,
    pub(super) done: Event,
    queued: bool,
}

impl HostMove {
    /// Once the copies queued last have ended, queues up to `budget` more bytes on `st` (always the same stream). True when all are
    /// done.
    pub fn pump(&mut self, hs: &mut HostStore, st: &Stream, budget: usize) -> Result<bool> {
        if self.queued && !self.done.query()? {
            return Ok(false);
        }
        self.queued = false;
        if self.list.is_empty() {
            return Ok(true);
        }
        let mut left = budget.max(1);
        while left > 0
            && let Some(p) = self.list.pop_front()
        {
            // Queued from here on, also when this one fails: the ones before it run.
            self.queued = true;
            left = left.saturating_sub(p.bytes);
            if self.to_host {
                p.range.copy_out_async(p.at, p.bytes, hs.mem_mut(p.e)?, p.off, st)?;
            } else {
                p.range.copy_in_async(p.at, p.bytes, hs.mem(p.e)?, p.off, st)?;
            }
        }
        self.done.record(st)?;
        Ok(false)
    }

    /// The rest at once; returns when done.
    pub fn flush(&mut self, hs: &mut HostStore, st: &Stream) -> Result<()> {
        while !self.pump(hs, st, usize::MAX)? {
            st.synchronize()?;
        }
        Ok(())
    }

    /// Queues nothing more and waits for what is queued: either end may go then.
    pub fn stop(&mut self, st: &Stream) -> Result<()> {
        self.list.clear();
        st.synchronize()?;
        self.queued = false;
        Ok(())
    }
}

impl ToHost<'_> {
    /// The first `elems` elements of `b` into a new extent; false when none fits.
    fn put<T: DeviceCopy>(&mut self, b: &DeviceBuffer<T>, elems: usize) -> Result<bool> {
        let Some(e) = self.hs.alloc(elems * size_of::<T>(), self.grow) else { return Ok(false) };
        self.got.push(HostPart { e, elems });
        match &mut self.later {
            Some(v) => pieces(v, b, 0, elems, e, 0)?,
            None => b.copy_range_to_host_async(0, elems, self.hs.mem_mut(e)?, e.off, self.st)?,
        }
        Ok(true)
    }

    pub(super) fn ck(&mut self, ck: &Checkpoint) -> Result<Option<HostCk>> {
        let k = self.got.len();
        for b in ck.parts() {
            if !self.put(b, b.len())? {
                return Ok(None);
            }
        }
        Ok(Some(HostCk { pos: ck.pos, run: ck.run, ple_history: ck.ple_history.clone(), parts: self.got[k..].to_vec() }))
    }

    /// KV-1: the in-place state of `sl` as [`Session::checkpoint`] and [`ToHost::ck`] would leave it on the host, read where it is.
    fn slot_ck(&mut self, sl: &StateSlot, q: &QsaSpec) -> Result<Option<HostCk>> {
        let k = self.got.len();
        for m in &sl.gdn {
            let MixState::Gdn { conv, ssm } = m else { return Err(bad("a QSA state among the GDN slots".into())) };
            if !(self.put(conv, conv.len())? && self.put(ssm, ssm.len())?) {
                return Ok(None);
            }
        }
        let (cmp, idim) = (q.compress as usize, q.index_head_dim as usize);
        let (tail, open) = ((cmp - 1) * idim, sl.pos as usize % cmp);
        for m in &sl.qsa {
            let MixState::Qsa { raw, .. } = m else { return Err(bad("a GDN state among the QSA slots".into())) };
            let Some(e) = self.hs.alloc(4 * tail, self.grow) else { return Ok(None) };
            self.got.push(HostPart { e, elems: tail });
            let ring = raw.len() / idim;
            for j in 0..open {
                let p = sl.pos as usize - open + j;
                match &mut self.later {
                    Some(v) => pieces(v, raw, (p % ring) * idim, idim, e, 4 * j * idim)?,
                    None => raw.copy_range_to_host_async((p % ring) * idim, idim, self.hs.mem_mut(e)?, e.off + 4 * j * idim, self.st)?,
                }
            }
        }
        for b in sl.ple_conv.iter().chain(&sl.ring.0).chain(&sl.ring.1) {
            if !self.put(b, b.len())? {
                return Ok(None);
            }
        }
        Ok(Some(HostCk { pos: sl.pos, run: sl.run, ple_history: sl.ple_history.clone(), parts: self.got[k..].to_vec() }))
    }

    /// A parked state: `ck`, then per QSA layer its K / V rows and block keys below `ck`'s boundary, then `chain`.
    pub(super) fn state<'b>(&mut self, ck: &Checkpoint, layers: &[(&'b QsaKv, &'b DeviceBuffer<f32>)], q: &QsaSpec, chain: Option<&Checkpoint>) -> Result<Option<HostParked>> {
        match self.ck(ck)? {
            Some(h) => self.rows(h, layers, q, chain),
            None => Ok(None),
        }
    }

    /// [`ToHost::state`] after its checkpoint `hck`.
    pub(super) fn rows<'b>(&mut self, hck: HostCk, layers: &[(&'b QsaKv, &'b DeviceBuffer<f32>)], q: &QsaSpec, chain: Option<&Checkpoint>) -> Result<Option<HostParked>> {
        let n = hck.pos as usize;
        let (kvh, hd, cmp, klen) = (q.kv_heads as usize, q.head_dim as usize, q.compress as usize, idx_key_len(q.index_head_dim as usize)?);
        let (e, s) = (n * kvh * hd, n * kvh);
        let (mut kv, mut bkeys) = (Vec::with_capacity(layers.len()), Vec::with_capacity(layers.len()));
        for &(x, b) in layers {
            let k = self.got.len();
            let ok = match x {
                QsaKv::F16 { kc, vc } => self.put(kc, e)? && self.put(vc, e)?,
                QsaKv::Fp8 { kc, vc, ks, vs } => self.put(kc, e)? && self.put(vc, e)? && self.put(ks, s)? && self.put(vs, s)?,
            };
            if !ok {
                return Ok(None);
            }
            kv.push(self.got[k..].to_vec());
            let nb = (n.div_ceil(cmp) * klen).min(b.len());
            if !self.put(b, nb)? {
                return Ok(None);
            }
            bkeys.push(self.got[self.got.len() - 1]);
        }
        let chain = match chain {
            Some(c) => match self.ck(c)? {
                Some(h) => Some(h),
                None => return Ok(None),
            },
            None => None,
        };
        Ok(Some(HostParked { ck: hck, kv, bkeys, chain }))
    }

    /// Only a synchronous submission may have queued pieces before failing.
    /// A failed drain leaves the extents allocated until its caller can retry.
    fn undo(self, pending: &mut Vec<Extent>) -> Result<()> {
        if self.later.is_none()
            && !self.got.is_empty()
            && let Err(e) = self.st.synchronize()
        {
            pending.extend(self.got.into_iter().map(|p| p.e));
            return Err(e);
        }
        for p in self.got {
            self.hs.free(p.e);
        }
        Ok(())
    }
}

/// Q4-24: `p`'s elements back into the first ones of `b` (exactly `want` of them), on `st`.
fn from_host<T: DeviceCopy>(b: &mut DeviceBuffer<T>, p: &HostPart, want: usize, hs: &HostStore, st: &Stream) -> Result<()> {
    if p.elems != want {
        return Err(bad(format!("host part of {} elements for {want}", p.elems)));
    }
    b.copy_range_from_host_async(0, hs.mem(p.e)?, p.e.off, want, st)
}

/// Q4-24: `h` into `ck` (of the same shapes), on `st`.
fn ck_from_host(ck: &mut Checkpoint, h: &HostCk, hs: &HostStore, st: &Stream) -> Result<()> {
    for (b, p) in ck.parts_mut().zip(&h.parts) {
        let n = b.len();
        from_host(b, p, n, hs, st)?;
    }
    ck.ple_history.clone_from(&h.ple_history);
    (ck.pos, ck.run) = (h.pos, h.run);
    Ok(())
}

/// Q4-24: whether `h` has `ck`'s parts (count and lengths).
fn same_shape(h: &HostCk, ck: &Checkpoint) -> bool {
    h.parts.len() == ck.parts().count() && h.parts.iter().zip(ck.parts()).all(|(p, b)| p.elems == b.len())
}

/// Q4-24: whether `h` has parts matching `lens` (count and element lengths), without allocating GPU buffers.
pub(super) fn same_shape_lens(h: &HostCk, lens: &[usize]) -> bool {
    h.parts.len() == lens.len() && h.parts.iter().zip(lens).all(|(p, &n)| p.elems == n)
}

/// Q4-21: a [`Checkpoint`] copied to page-locked host memory ([`PrefixCache::mark`]): its f32 buffers in one block, in the
/// order [`Checkpoint::parts`] lists them.
pub struct HostCheckpoint {
    pub(super) pos: u32,
    /// Taken at a prompt's end ([`PrefixCache::prefilled`]), not at a grid point.
    pub(super) tail: bool,
    /// Q4-21 (ASTRAL_Q4_REUSE_END): taken at the last launch boundary before a prompt's last `end` tokens
    /// ([`PrefixCache::end_point`]), not at a grid point.
    pub(super) end: bool,
    pub(super) run: RunId,
    pub(super) buf: PinnedBuffer<f32>,
    pub(super) ple_history: Vec<i64>,
}

impl Checkpoint {
    /// Every f32 buffer, in a fixed order (GDN conv / recurrence pairs, the QSA raw tails, PLE convs, the draft ring).
    pub(super) fn parts(&self) -> impl Iterator<Item = &DeviceBuffer<f32>> {
        self.gdn.iter().flat_map(|(a, b)| [a, b]).chain(&self.raw_tail).chain(&self.ple_conv).chain(&self.draft)
    }

    fn parts_mut(&mut self) -> impl Iterator<Item = &mut DeviceBuffer<f32>> {
        self.gdn.iter_mut().flat_map(|(a, b)| [a, b]).chain(&mut self.raw_tail).chain(&mut self.ple_conv).chain(&mut self.draft)
    }

    /// f32 values it holds.
    pub(super) fn floats(&self) -> usize {
        self.parts().map(DeviceBuffer::len).sum()
    }
}

impl Session {
    /// Q4-21: `ck` into `h` (sized [`Checkpoint::floats`]) on `copy` (asynchronous: the caller waits on `copy` before it reads
    /// `h` or writes `ck`), or on the session's stream when `copy` is None (returns once done).
    pub(super) fn checkpoint_to_host(&self, ck: &Checkpoint, h: &mut HostCheckpoint, copy: Option<&Stream>) -> Result<()> {
        if h.buf.len() != ck.floats() {
            return Err(bad(format!("host checkpoint of {} values for {}", h.buf.len(), ck.floats())));
        }
        let st = copy.unwrap_or(&self.stream);
        let mut at = 0;
        for p in ck.parts() {
            p.copy_to_pinned_async(&mut h.buf, at, st)?;
            at += p.len();
        }
        if copy.is_none() {
            self.stream.synchronize()?;
        }
        h.ple_history.clone_from(&ck.ple_history);
        (h.pos, h.run) = (ck.pos, ck.run);
        Ok(())
    }

    /// Q4-21: `h` back into `ck`, ordered before anything later on the session's stream.
    pub(super) fn checkpoint_from_host(&self, ck: &mut Checkpoint, h: &HostCheckpoint) -> Result<()> {
        if h.buf.len() != ck.floats() {
            return Err(bad(format!("host checkpoint of {} values for {}", h.buf.len(), ck.floats())));
        }
        let mut at = 0;
        for p in ck.parts_mut() {
            let n = p.len();
            p.copy_from_pinned_at_async(&h.buf, at, &self.stream)?;
            at += n;
        }
        ck.ple_history.clone_from(&h.ple_history);
        (ck.pos, ck.run) = (h.pos, h.run);
        Ok(())
    }
}

pub(super) fn txn_err(e: TxnError) -> AstralError {
    bad(format!("state transaction: {e}"))
}

impl Session {
    /// Q4-18: copies the in-place state at the committed boundary into `ck` (its buffers allocated on first use).
    pub fn checkpoint(&mut self, ck: &mut Option<Checkpoint>) -> Result<()> {
        self.checkpoint_on(ck, true)
    }

    /// Q4-21: [`Session::checkpoint`] with the copies only queued on the session's stream (`sync` false): later work on the
    /// stream runs after them; another stream must wait for an event recorded after this.
    pub(super) fn checkpoint_on(&mut self, ck: &mut Option<Checkpoint>, sync: bool) -> Result<()> {
        self.usable()?;
        if self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() {
            return Err(bad("checkpoint: an open step, an MTP draft or a looped plan".into()));
        }
        self.settle()?;
        if ck.is_none()
            && let Some(c) = self.pooled_checkpoint()?
        {
            *ck = Some(c);
        }
        if ck.is_none() {
            let z = |b: &DeviceBuffer<f32>| DeviceBuffer::<f32>::zeroed(&self.ctx, b.len());
            let mut gdn = Vec::with_capacity(self.gdn.len());
            for m in &self.gdn {
                let MixState::Gdn { conv, ssm } = m else {
                    return Err(bad("a QSA state among the GDN slots".into()));
                };
                gdn.push((z(conv)?, z(ssm)?));
            }
            let ple_conv = self.ple_conv.iter().map(z).collect::<Result<Vec<_>>>()?;
            let q = &self.w.spec.qsa;
            let tail = (q.compress as usize - 1) * q.index_head_dim as usize;
            let raw_tail = self.qsa.iter().map(|_| DeviceBuffer::<f32>::zeroed(&self.ctx, tail)).collect::<Result<Vec<_>>>()?;
            *ck = Some(Checkpoint { pos: 0, run: RunId::NONE, gdn, raw_tail, ple_conv, ple_history: Vec::new(), draft: Vec::new() });
        }
        let c = ck.as_mut().expect("allocated above");
        let Session { gdn, qsa, w, ple_conv, ple_history, stream, draft, ctx, pos, run, .. } = self;
        let (cmp, idim) = (w.spec.qsa.compress as usize, w.spec.qsa.index_head_dim as usize);
        let open = *pos as usize % cmp;
        for (m, t) in qsa.iter().zip(&mut c.raw_tail) {
            let MixState::Qsa { raw, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            let ring = raw.len() / idim;
            for j in 0..open {
                let p = *pos as usize - open + j;
                t.copy_range_from_async(j * idim, raw, (p % ring) * idim, idim, stream)?;
            }
        }
        for (m, (c2, s2)) in gdn.iter().zip(&mut c.gdn) {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            c2.copy_from_device_async(conv, stream)?;
            s2.copy_from_device_async(ssm, stream)?;
        }
        for (c2, p) in c.ple_conv.iter_mut().zip(ple_conv.iter()) {
            c2.copy_from_device_async(p, stream)?;
        }
        match draft.as_ref() {
            Some(d) => d.save_ring(ctx, stream, &mut c.draft)?,
            None => c.draft.clear(),
        }
        if sync {
            stream.synchronize()?;
        }
        c.ple_history.clone_from(ple_history);
        (c.pos, c.run) = (*pos, *run);
        Ok(())
    }

    /// Q4-18: back to `ck`'s boundary, which the session has run past without a reset since.
    pub fn rewind(&mut self, ck: &Checkpoint) -> Result<()> {
        self.usable()?;
        if self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() {
            return Err(bad("rewind: an open step, an MTP draft or a looped plan".into()));
        }
        if !ck.run.is(self.run)
            || u64::from(ck.pos) > self.committed()
            || ck.gdn.len() != self.gdn.len()
            || ck.raw_tail.len() != self.qsa.len()
            || ck.ple_conv.len() != self.ple_conv.len()
            || ck.draft.is_empty() != self.draft.is_none()
        {
            return Err(bad(format!("rewind to {} from {}: not this session's run", ck.pos, self.committed())));
        }
        self.load_checkpoint(ck)
    }

    /// Q4-18 / Q4-23: the in-place state of `ck` loaded (the caller checked that the QSA rows below its boundary are its run's).
    pub(super) fn load_checkpoint(&mut self, ck: &Checkpoint) -> Result<()> {
        self.poisoned = true;
        self.forget_kept();
        if let Some(d) = self.draft.as_mut() {
            d.drop_bank();
        }
        for (m, (c2, s2)) in self.gdn.iter_mut().zip(&ck.gdn) {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            conv.copy_from_device_async(c2, &self.stream)?;
            ssm.copy_from_device_async(s2, &self.stream)?;
        }
        let (cmp, idim) = (self.w.spec.qsa.compress as usize, self.w.spec.qsa.index_head_dim as usize);
        let open = ck.pos as usize % cmp;
        for (m, t) in self.qsa.iter_mut().zip(&ck.raw_tail) {
            let MixState::Qsa { raw, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            let ring = raw.len() / idim;
            for j in 0..open {
                let p = ck.pos as usize - open + j;
                raw.copy_range_from_async((p % ring) * idim, t, j * idim, idim, &self.stream)?;
            }
        }
        for (p, c2) in self.ple_conv.iter_mut().zip(&ck.ple_conv) {
            p.copy_from_device_async(c2, &self.stream)?;
        }
        if let Some(d) = self.draft.as_mut() {
            d.load_ring(&self.stream, &ck.draft)?;
        }
        self.stream.synchronize()?;
        self.ple_history.clone_from(&ck.ple_history);
        self.pos = ck.pos;
        self.txn.reset();
        self.txn.advance(u64::from(ck.pos)).map_err(txn_err)?;
        self.pending.clear();
        self.poisoned = false;
        Ok(())
    }

    /// Q4-23: device bytes [`Session::park`] takes for `n` tokens and the prompt-end checkpoint a parked conversation keeps
    /// beside it (the draft's ring at its own size, [`GpuDraft::ring_bytes`]).
    pub fn park_bytes(&self, n: usize) -> usize {
        let q = &self.w.spec.qsa;
        let (cmp, idim) = (q.compress as usize, q.index_head_dim as usize);
        let cap = (self.capacity as usize).max(1);
        let rows: usize = self
            .qsa
            .iter()
            .map(|m| match m {
                MixState::Qsa { kv, bkeys, .. } => kv.bytes() / cap * n.max(1) + 4 * (n.div_ceil(cmp) * (bkeys.len() / (cap / cmp).max(1))).min(bkeys.len()).max(1),
                MixState::Gdn { .. } => 0,
            })
            .sum();
        let fixed: usize = self
            .gdn
            .iter()
            .map(|m| match m {
                MixState::Gdn { conv, ssm } => conv.bytes() + ssm.bytes(),
                MixState::Qsa { .. } => 0,
            })
            .sum::<usize>()
            + self.ple_conv.iter().map(DeviceBuffer::bytes).sum::<usize>()
            + self.qsa.len() * 4 * (cmp - 1) * idim
            + self.draft.as_ref().map_or(0, GpuDraft::ring_bytes);
        rows + 2 * fixed
    }

    /// Device bytes free now (`cuMemGetInfo`), for [`Session::park`]'s admission.
    pub fn device_free(&self) -> Result<usize> {
        Ok(self.ctx.mem_info()?.0)
    }

    /// Q4-23 (`ASTRAL_Q4_PARK`): the state at the committed boundary copied to device buffers of its own: the QSA K / V rows and
    /// indexer block keys below the boundary and a [`Checkpoint`] of the rest. Another conversation can then run on the session
    /// (a reset included) and this one come back by [`Session::unpark`] without a prefill, bit for bit.
    pub fn park(&mut self) -> Result<Parked> {
        let mut ck = None;
        self.checkpoint(&mut ck)?;
        let ck = ck.ok_or_else(|| bad("park: no checkpoint".into()))?;
        let n = ck.pos as usize;
        let q = &self.w.spec.qsa;
        let (kvh, hd, cmp, klen) = (q.kv_heads as usize, q.head_dim as usize, q.compress as usize, idx_key_len(q.index_head_dim as usize)?);
        let (mut kv, mut bkeys) = (Vec::with_capacity(self.qsa.len()), Vec::with_capacity(self.qsa.len()));
        for m in &self.qsa {
            let MixState::Qsa { kv: src, bkeys: bk, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            let mut d = QsaKv::new(&self.ctx, n.max(1), kvh, hd, matches!(src, QsaKv::Fp8 { .. }))?;
            d.copy_rows(src, 0, 0, n, kvh, hd, &self.stream)?;
            let nb = (n.div_ceil(cmp) * klen).min(bk.len());
            let mut b = DeviceBuffer::<f32>::zeroed(&self.ctx, nb.max(1))?;
            b.copy_range_from_async(0, bk, 0, nb, &self.stream)?;
            kv.push(d);
            bkeys.push(b);
        }
        self.stream.synchronize()?;
        Ok(Parked { ck, kv, bkeys })
    }

    /// Q4-23: back to a parked state (see [`Session::park`]); the checkpoints taken on this session before are void after it
    /// (their QSA rows are gone) except `also`, a checkpoint of the parked run below its boundary, which is valid again (one of
    /// another run stays void).
    pub fn unpark(&mut self, p: &Parked, also: Option<&mut Checkpoint>) -> Result<()> {
        if self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() {
            return Err(bad("unpark: an open step, an MTP draft or a looped plan".into()));
        }
        let n = p.ck.pos as usize;
        if n > self.capacity as usize || p.kv.len() != self.qsa.len() || p.ck.gdn.len() != self.gdn.len() || p.ck.ple_conv.len() != self.ple_conv.len() || p.ck.draft.is_empty() != self.draft.is_none()
        {
            return Err(bad(format!("unpark at {n}: not this session's state")));
        }
        let q = &self.w.spec.qsa;
        let (kvh, hd) = (q.kv_heads as usize, q.head_dim as usize);
        // A failure part-way leaves the session poisoned (reset() clears it).
        self.poisoned = true;
        for (m, (d, b)) in self.qsa.iter_mut().zip(p.kv.iter().zip(&p.bkeys)) {
            let MixState::Qsa { kv, bkeys, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            kv.copy_rows(d, 0, 0, n, kvh, hd, &self.stream)?;
            let nb = b.len().min(bkeys.len());
            bkeys.copy_range_from_async(0, b, 0, nb, &self.stream)?;
        }
        self.poisoned = false;
        self.load_checkpoint(&p.ck)?;
        self.new_run();
        if let Some(c) = also.filter(|c| c.run.is(p.ck.run)) {
            if c.pos > p.ck.pos {
                return Err(bad(format!("unpark: a checkpoint at {} past the parked boundary {}", c.pos, p.ck.pos)));
            }
            c.run = self.run;
        }
        Ok(())
    }

    /// Q4-24 (`ASTRAL_Q4_HOST_PARK`): `p` and its conversation's prompt-end checkpoint `chain` copied into host extents of `hs` on `copy`
    /// (asynchronous: the caller keeps `p` and `chain` alive and waits on `copy` before it reads the copy or drops them).
    /// None when `hs` has no room (nothing is held then); `grow`: new host chunks may be taken for it now.
    pub fn park_to_host(&self, p: &Parked, chain: Option<&Checkpoint>, hs: &mut HostStore, copy: &Stream, grow: bool) -> Result<Option<HostParked>> {
        let layers: Vec<(&QsaKv, &DeviceBuffer<f32>)> = p.kv.iter().zip(&p.bkeys).collect();
        // The copies start after the work queued so far on the session's stream (which wrote `p` and `chain`).
        let ready = Event::new_untimed(&self.ctx)?;
        ready.record(&self.stream)?;
        copy.wait_event(&ready)?;
        let mut t = ToHost { hs, st: copy, got: Vec::new(), grow, later: None };
        match t.state(&p.ck, &layers, &self.w.spec.qsa, chain) {
            Ok(Some(h)) => Ok(Some(h)),
            r => {
                t.undo(&mut Vec::new())?;
                r
            }
        }
    }

    /// Q4-24: [`Session::park`] straight into host extents of `hs` (when the device cannot hold the parked copy): returns once
    /// the copies are done. None when `hs` has no room.
    pub fn park_host_direct(&mut self, chain: Option<&Checkpoint>, hs: &mut HostStore) -> Result<Option<HostParked>> {
        let mut ck = None;
        self.checkpoint(&mut ck)?;
        let ck = ck.ok_or_else(|| bad("park: no checkpoint".into()))?;
        let mut layers = Vec::with_capacity(self.qsa.len());
        for m in &self.qsa {
            let MixState::Qsa { kv, bkeys, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            layers.push((kv, bkeys));
        }
        let mut t = ToHost { hs, st: &self.stream, got: Vec::new(), grow: true, later: None };
        let r = t.state(&ck, &layers, &self.w.spec.qsa, chain);
        // The copies read the live state and `ck`, which goes at the end of this call.
        let w = self.stream.synchronize();
        match (r, w) {
            (Ok(Some(h)), Ok(())) => Ok(Some(h)),
            (r, w) => {
                t.undo(&mut Vec::new())?;
                w?;
                r
            }
        }
    }

    /// Q4-24: back to a host-parked state, as [`Session::unpark`]: the K / V rows, block keys, GDN states, QSA raw tails, PLE
    /// conv buffers and draft context ring go straight from host memory into the session's live buffers, and `h`'s prompt-end
    /// checkpoint (when present) into a new device checkpoint in `chain` (None when `h` has none). Returns once done (also after
    /// a failure); `h` can be released then.
    pub fn unpark_host(&mut self, h: &HostParked, hs: &HostStore, chain: &mut Option<Checkpoint>) -> Result<()> {
        let r = self.unpark_host_copies(h, hs, chain);
        // The copies read `h`'s host memory: they end before the caller can give it back.
        let w = self.stream.synchronize();
        r.and(w)
    }

    /// Lengths of [`Checkpoint::parts`] for this session's live state, without allocating GPU buffers.
    fn live_checkpoint_lens(&self) -> Result<Vec<usize>> {
        let q = &self.w.spec.qsa;
        let tail = (q.compress as usize - 1) * q.index_head_dim as usize;
        let mut lens = Vec::with_capacity(2 * self.gdn.len() + self.qsa.len() + self.ple_conv.len() + self.draft.as_ref().map_or(0, |d| d.ring_shape().0));
        for m in &self.gdn {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            lens.push(conv.len());
            lens.push(ssm.len());
        }
        for m in &self.qsa {
            if !matches!(m, MixState::Qsa { .. }) {
                return Err(bad("a GDN state among the QSA slots".into()));
            }
            lens.push(tail);
        }
        lens.extend(self.ple_conv.iter().map(DeviceBuffer::len));
        if let Some(d) = &self.draft {
            lens.extend(d.ring_lens());
        }
        Ok(lens)
    }

    /// Allocates an empty, shape-matched [`Checkpoint`] from the block pool when available, else standalone device buffers.
    fn alloc_empty_checkpoint(&self) -> Result<Checkpoint> {
        if let Some(c) = self.pooled_checkpoint()? {
            return Ok(c);
        }
        let z = |b: &DeviceBuffer<f32>| DeviceBuffer::<f32>::zeroed(&self.ctx, b.len());
        let mut gdn = Vec::with_capacity(self.gdn.len());
        for m in &self.gdn {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            gdn.push((z(conv)?, z(ssm)?));
        }
        let ple_conv = self.ple_conv.iter().map(z).collect::<Result<Vec<_>>>()?;
        let q = &self.w.spec.qsa;
        let tail = (q.compress as usize - 1) * q.index_head_dim as usize;
        let raw_tail = self.qsa.iter().map(|_| DeviceBuffer::<f32>::zeroed(&self.ctx, tail)).collect::<Result<Vec<_>>>()?;
        let draft = match &self.draft {
            Some(d) => d.ring_lens().map(|len| DeviceBuffer::<f32>::zeroed(&self.ctx, len)).collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        Ok(Checkpoint { pos: 0, run: RunId::NONE, gdn, raw_tail, ple_conv, ple_history: Vec::new(), draft })
    }

    pub(super) fn unpark_host_copies(&mut self, h: &HostParked, hs: &HostStore, chain: &mut Option<Checkpoint>) -> Result<()> {
        if self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() {
            return Err(bad("unpark: an open step, an MTP draft or a looped plan".into()));
        }
        let n = h.ck.pos as usize;
        let q = &self.w.spec.qsa;
        let (kvh, hd, cmp, idim) = (q.kv_heads as usize, q.head_dim as usize, q.compress as usize, q.index_head_dim as usize);
        if n > self.capacity as usize || h.kv.len() != self.qsa.len() || h.bkeys.len() != self.qsa.len() {
            return Err(bad(format!("unpark at {n}: not this session's state")));
        }
        let lens = self.live_checkpoint_lens()?;
        if !same_shape_lens(&h.ck, &lens) || h.own_chain().is_some_and(|c| !same_shape_lens(c, &lens) || c.pos > h.ck.pos) {
            return Err(bad(format!("unpark at {n}: not this session's state")));
        }
        let (e, s) = (n * kvh * hd, n * kvh);
        for (m, (parts, b)) in self.qsa.iter().zip(h.kv.iter().zip(&h.bkeys)) {
            let MixState::Qsa { kv, bkeys, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            match (kv, parts.as_slice()) {
                (QsaKv::F16 { .. }, [a, b2]) if a.elems == e && b2.elems == e => {}
                (QsaKv::Fp8 { .. }, [a, b2, c, d]) if a.elems == e && b2.elems == e && c.elems == s && d.elems == s => {}
                (QsaKv::F16 { .. }, [_, _]) | (QsaKv::Fp8 { .. }, [_, _, _, _]) => {
                    return Err(bad(format!("unpark at {n}: not this session's state")));
                }
                _ => return Err(bad("host K / V parts of another kind".into())),
            }
            if b.elems > bkeys.len() {
                return Err(bad(format!("host part of {} elements for {}", b.elems, bkeys.len())));
            }
        }
        if !self.reserve_rows(n)? {
            return Err(bad(format!("unpark at {n}: the block pool has no room")));
        }
        let chain_ck = if h.own_chain().is_some() { Some(self.alloc_empty_checkpoint()?) } else { None };
        // A failure part-way leaves the session poisoned (reset() clears it).
        self.poisoned = true;
        self.forget_kept();
        if let Some(d) = self.draft.as_mut() {
            d.drop_bank();
        }
        for (m, (parts, b)) in self.qsa.iter_mut().zip(h.kv.iter().zip(&h.bkeys)) {
            let MixState::Qsa { kv, bkeys, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            match (kv, parts.as_slice()) {
                (QsaKv::F16 { kc, vc }, [a, b2]) => {
                    from_host(kc, a, e, hs, &self.stream)?;
                    from_host(vc, b2, e, hs, &self.stream)?;
                }
                (QsaKv::Fp8 { kc, vc, ks, vs }, [a, b2, c, d]) => {
                    from_host(kc, a, e, hs, &self.stream)?;
                    from_host(vc, b2, e, hs, &self.stream)?;
                    from_host(ks, c, s, hs, &self.stream)?;
                    from_host(vs, d, s, hs, &self.stream)?;
                }
                _ => return Err(bad("host K / V parts of another kind".into())),
            }
            let nb = b.elems.min(bkeys.len());
            from_host(bkeys, b, nb, hs, &self.stream)?;
        }
        let mut parts = h.ck.parts.iter();
        let other = || bad(format!("unpark at {n}: not this session's state"));
        for m in &mut self.gdn {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            let (cn, sn) = (conv.len(), ssm.len());
            from_host(conv, parts.next().ok_or_else(other)?, cn, hs, &self.stream)?;
            from_host(ssm, parts.next().ok_or_else(other)?, sn, hs, &self.stream)?;
        }
        for m in &mut self.qsa {
            let MixState::Qsa { raw, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            let p = parts.next().ok_or_else(other)?;
            let ring = raw.len() / idim;
            for (dst_off, src_off, elems) in raw_tail_scatter_ops(h.ck.pos, cmp, idim, ring, p.e.off) {
                raw.copy_range_from_host_async(dst_off, hs.mem(p.e)?, src_off, elems, &self.stream)?;
            }
        }
        for b in &mut self.ple_conv {
            let bn = b.len();
            from_host(b, parts.next().ok_or_else(other)?, bn, hs, &self.stream)?;
        }
        if let Some(d) = self.draft.as_mut() {
            let draft_parts: Vec<(Extent, usize)> = parts.by_ref().map(|p| (p.e, p.elems)).collect();
            d.load_ring_from_host(&self.stream, hs, &draft_parts)?;
        }
        self.ple_history.clone_from(&h.ck.ple_history);
        self.pos = h.ck.pos;
        self.txn.reset();
        self.txn.advance(u64::from(h.ck.pos)).map_err(txn_err)?;
        self.pending.clear();
        self.poisoned = false;
        self.new_run();
        *chain = match (chain_ck, h.own_chain()) {
            (Some(mut ck), Some(c)) => {
                ck_from_host(&mut ck, c, hs, &self.stream)?;
                ck.run = self.run;
                Some(ck)
            }
            _ => None,
        };
        Ok(())
    }

    /// Q4-18 / KV-1: the state starts a run of its own: checkpoints of other runs do not match it from here.
    fn new_run(&mut self) {
        self.run = self.runs.start();
    }

    /// KV-1 (`ASTRAL_Q4_KVPOOL`): from now on conversations' states live in `bytes` of device memory shared block by block, at most
    /// `max` of them at a time. Call it after the draft is attached (without a ring of its own) and before the first token: the
    /// session's fixed state buffers are freed first, then the pool is made.
    pub fn enable_pool(&mut self, bytes: usize, max: usize) -> Result<()> {
        if self.pos != 0 || self.txn.committed() != 0 || self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() || self.kvp.is_some() || max < 2 {
            return Err(bad("the block pool: before the first token, once, on the trunk plan without an MTP draft, for at least 2 states".into()));
        }
        let granule = astral_gpu::VirtualRange::granularity(&self.ctx)?;
        let q = &self.w.spec.qsa;
        let cap = self.capacity as usize;
        let QsaLengths { kv, row, scales, tail } = QsaLengths::new(q, cap, self.kv8)?;
        let Some(MixState::Qsa { raw, bkeys, .. }) = self.qsa.first() else { return Err(bad("the block pool: a plan without QSA layers".into())) };
        let shape = SlotShape {
            row,
            layers: self.qsa.len(),
            fp8: self.kv8,
            kv,
            scales,
            raw: raw.len(),
            bkeys: bkeys.len(),
            gdn: self
                .gdn
                .iter()
                .map(|m| match m {
                    MixState::Gdn { conv, ssm } => Ok((conv.len(), ssm.len())),
                    MixState::Qsa { .. } => Err(bad("a QSA state among the GDN slots".into())),
                })
                .collect::<Result<_>>()?,
            ple: self.ple_conv.iter().map(DeviceBuffer::len).collect(),
            ring: self.draft.as_ref().map_or((0, 0), GpuDraft::ring_shape),
        };
        let layout = PoolLayout::new(shape, cap, granule, tail)?;
        // Reject an undersized pool while the original state is still intact.
        layout.check_size(bytes)?;
        self.stream.synchronize()?;
        self.clear_graphs();
        self.snap = None;
        (self.gdn, self.qsa, self.ple_conv) = (Vec::new(), Vec::new(), Vec::new());
        let blocks = BlockPool::new(&self.ctx, bytes)?;
        self.kvp = Some(KvPool { blocks, layout, spare: Default::default(), alive: Arc::new(()), max });
        let sl = self.fresh_state()?.ok_or_else(|| bad("the block pool: no room for the first state".into()))?;
        let StateSlot { gdn, qsa, ple_conv, ple_history, mut ring, pos, txn, run, execs, mut draft_graph, mem, .. } = sl;
        (self.gdn, self.qsa, self.ple_conv, self.ple_history) = (gdn, qsa, ple_conv, ple_history);
        (self.pos, self.txn, self.run, self.graph.execs, self.mem) = (pos, txn, run, execs, Some(mem));
        if let Some(d) = self.draft.as_mut() {
            d.exchange(&mut ring, &mut draft_graph);
        }
        Ok(())
    }

    /// KV-1: whether states live in a block pool.
    pub fn pooled(&self) -> bool {
        self.kvp.is_some()
    }

    /// KV-1: (free bytes, all bytes) of the block pool.
    pub fn pool_bytes(&self) -> (usize, usize) {
        self.kvp.as_ref().map_or((0, 0), |p| (p.blocks.available() * p.blocks.granule(), p.blocks.total() * p.blocks.granule()))
    }

    /// KV-1: device bytes of a checkpoint and of a state's fixed part.
    pub fn pool_fixed(&self) -> (usize, usize) {
        self.kvp.as_ref().map_or((0, 0), |p| {
            let layout = &p.layout;
            (layout.checkpoint_blocks * layout.granule, layout.fixed_blocks * layout.granule)
        })
    }

    /// KV-2: pool bytes of a conversation that holds `rows` rows, its prompt-end checkpoint included.
    pub fn pool_need(&self, rows: usize) -> usize {
        self.kvp.as_ref().map_or(0, |p| p.layout.need(rows))
    }

    /// KV-1: an empty checkpoint in blocks of the pool; None without a pool or when it has too few free (the caller then allocates
    /// it on its own).
    fn pooled_checkpoint(&self) -> Result<Option<Checkpoint>> {
        let Some(p) = &self.kvp else { return Ok(None) };
        let layout = &p.layout;
        let lens = &layout.checkpoint_lens;
        let range = p.blocks.range(layout.checkpoint_blocks * layout.granule)?;
        if !range.map(0, layout.checkpoint_blocks)? {
            return Ok(None);
        }
        let mut off = 0;
        let mut b = Vec::with_capacity(lens.len());
        for &n in lens {
            b.push(DeviceBuffer::<f32>::in_range(&range, off, n)?);
            off += (4 * n).next_multiple_of(256);
        }
        let mut it = b.into_iter();
        let gdn: Vec<_> = (0..layout.shape.gdn.len()).filter_map(|_| Some((it.next()?, it.next()?))).collect();
        let raw_tail: Vec<_> = it.by_ref().take(layout.shape.layers).collect();
        let ple_conv: Vec<_> = it.by_ref().take(layout.shape.ple.len()).collect();
        Ok(Some(Checkpoint { pos: 0, run: RunId::NONE, gdn, raw_tail, ple_conv, ple_history: Vec::new(), draft: it.collect() }))
    }

    /// KV-1: a state as after a reset: a spare one or a new one, its fixed part mapped. None when the pool has too few free blocks
    /// or every state is in use.
    pub fn fresh_state(&mut self) -> Result<Option<StateSlot>> {
        let Some(p) = &self.kvp else { return Err(bad("no block pool".into())) };
        let layout = &p.layout;
        let sh = &layout.shape;
        if p.blocks.available() < layout.fixed_blocks {
            return Ok(None);
        }
        let spare = p.spare.lock().map_err(|_| bad("spare states poisoned".into()))?.pop();
        let mut sl = match spare {
            Some(s) => s,
            None if Arc::strong_count(&p.alive) > p.max => return Ok(None),
            None => {
                let g = layout.granule;
                let range = p.blocks.range((layout.fixed_at() + layout.fixed_blocks) * g)?;
                let mut off = layout.fixed_at() * g;
                let mut fixed = |n: usize| {
                    let b = DeviceBuffer::<f32>::in_range(&range, off, n);
                    off += (4 * n).next_multiple_of(256);
                    b
                };
                let mut qsa = Vec::with_capacity(sh.layers);
                for l in 0..sh.layers {
                    let (k, v) = (2 * l * layout.region * g, (2 * l + 1) * layout.region * g);
                    let kv = if sh.fp8 {
                        QsaKv::Fp8 { kc: DeviceBuffer::in_range(&range, k, sh.kv)?, vc: DeviceBuffer::in_range(&range, v, sh.kv)?, ks: fixed(sh.scales)?, vs: fixed(sh.scales)? }
                    } else {
                        QsaKv::F16 { kc: DeviceBuffer::in_range(&range, k, sh.kv)?, vc: DeviceBuffer::in_range(&range, v, sh.kv)? }
                    };
                    qsa.push(MixState::Qsa { kv, raw: fixed(sh.raw)?, bkeys: fixed(sh.bkeys)? });
                }
                let gdn = sh.gdn.iter().map(|&(c, s)| -> Result<MixState> { Ok(MixState::Gdn { conv: fixed(c)?, ssm: fixed(s)? }) }).collect::<Result<_>>()?;
                let ple_conv = sh.ple.iter().map(|&n| fixed(n)).collect::<Result<_>>()?;
                let mut half = || (0..sh.ring.0 / 2).map(|_| fixed(sh.ring.1)).collect::<Result<Vec<_>>>();
                let ring = (half()?, half()?);
                StateSlot {
                    gdn,
                    qsa,
                    ple_conv,
                    ple_history: Vec::new(),
                    ring,
                    pos: 0,
                    txn: StateTxn::new(u64::from(self.capacity)),
                    run: RunId::NONE,
                    execs: Vec::new(),
                    draft_graph: None,
                    snap_batch: None,
                    staged: None,
                    unmade: Unmade::default(),
                    unfed: Unmade::default(),
                    mem: SlotMem { range, rows: 0, _alive: p.alive.clone() },
                }
            }
        };
        if !sl.mem.range.map(layout.fixed_at(), layout.fixed_blocks)? {
            return Ok(None);
        }
        sl.ple_history = vec![i64::from(self.w.spec.eos[0]); (self.w.spec.ple.ngram - 1) as usize];
        sl.pos = 0;
        sl.txn.reset();
        (sl.unmade, sl.unfed) = (Unmade::default(), Unmade::default());
        sl.run = self.runs.start();
        Ok(Some(sl))
    }

    /// KV-1: runs on `sl` from here; returns the state it ran on, its blocks past the boundary given back. Copies nothing. The
    /// checkpoints of either stay valid for it.
    pub fn swap_state(&mut self, mut sl: StateSlot) -> Result<StateSlot> {
        if self.txn.open_step().is_some() {
            return Err(bad("swap of states with an open step".into()));
        }
        // A state left by a failure is as good as gone: nothing to update.
        if self.poisoned {
            self.forget_kept();
        }
        self.settle()?;
        self.stream.synchronize()?;
        self.trim_rows(self.pos as usize)?;
        self.exchange(&mut sl)?;
        (self.staged, sl.staged) = (None, None);
        self.poisoned = false;
        Ok(sl)
    }

    /// KV-2 (`ASTRAL_Q4_SESSIONS`): runs on `sl` from here, the state it ran on left in `sl` as it is: no wait, no block given back and
    /// nothing copied, so that running conversations can take turns round by round. Work still queued for the old state stays ahead
    /// of the new one's on the session's stream. Refused, with nothing changed, inside a speculative step or after a failure.
    pub fn exchange_state(&mut self, sl: &mut StateSlot) -> Result<()> {
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("exchange of states with an open step".into()));
        }
        self.exchange(sl)
    }

    pub(super) fn exchange(&mut self, sl: &mut StateSlot) -> Result<()> {
        let Some(mem) = self.mem.as_mut() else { return Err(bad("no block pool".into())) };
        std::mem::swap(mem, &mut sl.mem);
        std::mem::swap(&mut self.gdn, &mut sl.gdn);
        std::mem::swap(&mut self.qsa, &mut sl.qsa);
        std::mem::swap(&mut self.ple_conv, &mut sl.ple_conv);
        std::mem::swap(&mut self.ple_history, &mut sl.ple_history);
        std::mem::swap(&mut self.pos, &mut sl.pos);
        std::mem::swap(&mut self.txn, &mut sl.txn);
        std::mem::swap(&mut self.run, &mut sl.run);
        std::mem::swap(&mut self.unmade, &mut sl.unmade);
        std::mem::swap(&mut self.unfed, &mut sl.unfed);
        std::mem::swap(&mut self.graph.execs, &mut sl.execs);
        if let Some(d) = self.draft.as_mut() {
            d.exchange(&mut sl.ring, &mut sl.draft_graph);
        }
        if let Some(s) = self.snap.as_mut() {
            std::mem::swap(&mut s.batch, &mut sl.snap_batch);
        }
        // Rows built ahead are used only for the same tokens after the same history.
        let ahead = self.staged.take();
        self.staged = std::mem::replace(&mut sl.staged, ahead);
        self.pending.clear();
        Ok(())
    }

    /// KV-1: a state no conversation needs: its blocks go back, its addresses and graphs are kept for the next one.
    pub fn release_state(&self, sl: StateSlot) -> Result<()> {
        self.release(sl, true)
    }

    /// KV-2: [`Session::release_state`] without waiting for the GPU: only for a state whose copy to the host, which came after all work on
    /// it, has ended.
    pub fn release_copied(&self, sl: StateSlot) -> Result<()> {
        self.release(sl, false)
    }

    fn release(&self, mut sl: StateSlot, wait: bool) -> Result<()> {
        let Some(p) = &self.kvp else { return Err(bad("no block pool".into())) };
        if wait {
            sl.mem.range.unmap(0, usize::MAX)?;
        } else {
            sl.mem.range.unmap_idle(0, usize::MAX)?;
        }
        sl.mem.rows = 0;
        p.spare.lock().map_err(|_| bad("spare states poisoned".into()))?.push(sl);
        Ok(())
    }

    /// KV-1: the current state's K / V rows are mapped up to this row (all of them without a pool).
    pub fn rows_ready(&self) -> usize {
        self.mem.as_ref().map_or(usize::MAX, |m| m.rows)
    }

    /// A failed rollback can quarantine the active address range. Resetting
    /// positions cannot repair it, and the worker must stop taking new jobs.
    pub fn check_kv_range(&self) -> Result<()> {
        self.mem.as_ref().map_or(Ok(()), |m| m.range.ensure_usable())
    }

    /// KV-1: maps the current state's K / V rows below `rows` (at most the capacity). False, with nothing changed, when the pool has
    /// too few free blocks.
    pub fn reserve_rows(&mut self, rows: usize) -> Result<bool> {
        let (Some(p), Some(m)) = (&self.kvp, self.mem.as_mut()) else { return Ok(true) };
        map_rows(p, m, rows)
    }

    /// KV-2: [`Session::reserve_rows`] for a state the session does not run on.
    pub fn reserve_slot_rows(&self, sl: &mut StateSlot, rows: usize) -> Result<bool> {
        let Some(p) = &self.kvp else { return Err(bad("no block pool".into())) };
        map_rows(p, &mut sl.mem, rows)
    }

    /// KV-1: gives back the current state's K / V blocks that hold no row below `rows`.
    fn trim_rows(&mut self, rows: usize) -> Result<()> {
        let (Some(p), Some(m)) = (&self.kvp, self.mem.as_mut()) else { return Ok(()) };
        let layout = &p.layout;
        let (old, new) = (layout.blocks(m.rows), layout.blocks(rows));
        if new >= old {
            return Ok(());
        }
        m.rows = layout.mapped_rows(new);
        for (start, count) in layout.spans(new, old) {
            m.range.unmap(start, count)?;
        }
        Ok(())
    }

    /// KV-1: `sl` and its conversation's prompt-end checkpoint `chain` copied into host extents of `hs` on `copy`, as
    /// [`Session::park_to_host`] does for a copied state; the caller waits on `copy` before it reads the copy or releases `sl`.
    /// None when `hs` has no room (nothing is held then).
    pub fn slot_to_host(&self, sl: &StateSlot, chain: Option<&Checkpoint>, hs: &mut HostStore, copy: &Stream, grow: bool) -> Result<Option<HostParked>> {
        let t = ToHost { hs, st: copy, got: Vec::new(), grow, later: None };
        Ok(self.slot_out(sl, chain, t, &mut Vec::new())?.map(|(h, _)| h))
    }

    /// Copy a running request and wait. On a failed wait (including the rollback of a
    /// partial submission) keep the slot, checkpoint and returned extents until the stream drains.
    pub fn park_running(&self, sl: &StateSlot, chain: Option<&Checkpoint>, hs: &mut HostStore, copy: &Stream, pending: &mut Vec<Extent>) -> Result<Option<HostParked>> {
        let t = ToHost { hs, st: copy, got: Vec::new(), grow: true, later: None };
        let Some((h, _)) = self.slot_out(sl, chain, t, pending)? else { return Ok(None) };
        if let Err(e) = copy.synchronize() {
            pending.extend(h.into_extents());
            return Err(e);
        }
        Ok(Some(h))
    }

    /// KV-2: [`Session::slot_to_host`] as a [`HostMove`] on `copy`, nothing queued yet; no host chunk is taken for it. None also when the
    /// checkpoint is outside the block pool.
    pub fn slot_to_host_later(&self, sl: &StateSlot, chain: Option<&Checkpoint>, hs: &mut HostStore, copy: &Stream) -> Result<Option<(HostParked, HostMove)>> {
        if chain.is_some_and(|c| c.parts().any(|b| b.paged().is_none())) {
            return Ok(None);
        }
        let done = Event::new_untimed(&self.ctx)?;
        let t = ToHost { hs, st: copy, got: Vec::new(), grow: false, later: Some(VecDeque::new()) };
        Ok(self.slot_out(sl, chain, t, &mut Vec::new())?.map(|(h, list)| (h, HostMove { list: list.unwrap_or_default(), to_host: true, done, queued: false })))
    }

    #[allow(clippy::type_complexity)]
    fn slot_out(&self, sl: &StateSlot, chain: Option<&Checkpoint>, mut t: ToHost<'_>, pending: &mut Vec<Extent>) -> Result<Option<(HostParked, Option<VecDeque<Piece>>)>> {
        if sl.lacks() {
            return Err(bad("a copy of a state that still lacks updates".into()));
        }
        let mut layers = Vec::with_capacity(sl.qsa.len());
        for m in &sl.qsa {
            let MixState::Qsa { kv, bkeys, .. } = m else { return Err(bad("a GDN state among the QSA slots".into())) };
            layers.push((kv, bkeys));
        }
        // The copies start after the work queued so far on the session's stream (which wrote `sl` and `chain`).
        let ready = Event::new_untimed(&self.ctx)?;
        ready.record(&self.stream)?;
        t.st.wait_event(&ready)?;
        let q = &self.w.spec.qsa;
        let r = match t.slot_ck(sl, q) {
            Ok(Some(h)) => t.rows(h, &layers, q, chain),
            Ok(None) => Ok(None),
            Err(e) => Err(e),
        };
        match r {
            Ok(Some(h)) => Ok(Some((h, t.later))),
            r => {
                t.undo(pending)?;
                r.map(|_| None)
            }
        }
    }

    /// KV-2: `h` into `sl`, a state the session does not run on whose rows are mapped past `h`'s boundary, as [`Session::unpark_host`] leaves
    /// it, while others run: a [`HostMove`] and the conversation's prompt-end checkpoint to be, which [`Session::slot_arrived`] completes.
    /// None when the pool has no room for that checkpoint.
    pub fn slot_from_host_later(&self, sl: &StateSlot, h: &HostParked) -> Result<Option<(HostMove, Option<Checkpoint>)>> {
        let q = &self.w.spec.qsa;
        let (kvh, hd, cmp, idim) = (q.kv_heads as usize, q.head_dim as usize, q.compress as usize, q.index_head_dim as usize);
        let n = h.ck.pos as usize;
        let other = || bad(format!("a state at {n} from the host: not this session's"));
        if n > sl.mem.rows || h.kv.len() != sl.qsa.len() || h.bkeys.len() != sl.qsa.len() {
            return Err(other());
        }
        let ck = match h.own_chain() {
            Some(c) => {
                let Some(k) = self.pooled_checkpoint()? else { return Ok(None) };
                if !same_shape(c, &k) || c.pos > h.ck.pos {
                    return Err(other());
                }
                Some(k)
            }
            None => None,
        };
        let mut v = VecDeque::new();
        let (e, s) = (n * kvh * hd, n * kvh);
        let mut whole = |b: &DeviceBuffer<f32>, p: &HostPart, want: usize| if p.elems == want { pieces(&mut v, b, 0, want, p.e, 0) } else { Err(other()) };
        let mut parts = h.ck.parts.iter();
        let mut part = || parts.next().ok_or_else(other);
        for m in &sl.gdn {
            let MixState::Gdn { conv, ssm } = m else { return Err(other()) };
            whole(conv, part()?, conv.len())?;
            whole(ssm, part()?, ssm.len())?;
        }
        let tails = (0..sl.qsa.len()).map(|_| part()).collect::<Result<Vec<_>>>()?;
        for b in sl.ple_conv.iter().chain(&sl.ring.0).chain(&sl.ring.1) {
            whole(b, part()?, b.len())?;
        }
        if part().is_ok() {
            return Err(other());
        }
        if let (Some(k), Some(c)) = (&ck, h.own_chain()) {
            for (b, p) in k.parts().zip(&c.parts) {
                whole(b, p, b.len())?;
            }
        }
        for (m, (kvp, b)) in sl.qsa.iter().zip(h.kv.iter().zip(&h.bkeys)) {
            let MixState::Qsa { kv, bkeys, .. } = m else { return Err(other()) };
            whole(bkeys, b, b.elems.min(bkeys.len()))?;
            if let (QsaKv::Fp8 { ks, vs, .. }, [_, _, c, d]) = (kv, kvp.as_slice()) {
                whole(ks, c, s)?;
                whole(vs, d, s)?;
            }
        }
        let open = n % cmp;
        for (m, p) in sl.qsa.iter().zip(tails) {
            let MixState::Qsa { raw, .. } = m else { return Err(other()) };
            let ring = raw.len() / idim;
            if p.elems != (cmp - 1) * idim {
                return Err(other());
            }
            for j in 0..open {
                pieces(&mut v, raw, ((n - open + j) % ring) * idim, idim, p.e, 4 * j * idim)?;
            }
        }
        for (m, kvp) in sl.qsa.iter().zip(&h.kv) {
            let MixState::Qsa { kv, .. } = m else { return Err(other()) };
            let ok = kvp.iter().take(2).all(|p| p.elems == e);
            match (kv, kvp.as_slice()) {
                (QsaKv::F16 { kc, vc }, [a, b]) if ok => {
                    pieces(&mut v, kc, 0, e, a.e, 0)?;
                    pieces(&mut v, vc, 0, e, b.e, 0)?;
                }
                (QsaKv::Fp8 { kc, vc, .. }, [a, b, _, _]) if ok => {
                    pieces(&mut v, kc, 0, e, a.e, 0)?;
                    pieces(&mut v, vc, 0, e, b.e, 0)?;
                }
                _ => return Err(other()),
            }
        }
        Ok(Some((HostMove { list: v, to_host: false, done: Event::new_untimed(&self.ctx)?, queued: false }, ck)))
    }

    /// KV-2: after the [`HostMove`] of `h` into `sl` finished: the state is at `h`'s boundary, a run of its own, and `ck` its checkpoint.
    pub fn slot_arrived(&mut self, sl: &mut StateSlot, h: &HostParked, ck: &mut Option<Checkpoint>) -> Result<()> {
        sl.run = self.runs.start();
        sl.ple_history.clone_from(&h.ck.ple_history);
        sl.pos = h.ck.pos;
        sl.txn.reset();
        sl.txn.advance(u64::from(h.ck.pos)).map_err(txn_err)?;
        if let (Some(k), Some(c)) = (ck.as_mut(), h.own_chain()) {
            k.ple_history.clone_from(&c.ple_history);
            (k.pos, k.run) = (c.pos, sl.run);
        }
        Ok(())
    }

    /// KV-1: makes `n` spare states and captures their graphs, so that a new conversation's first launches do not. Returns the
    /// device bytes taken beside the pool.
    pub fn warm_states(&mut self, n: usize) -> Result<usize> {
        let free0 = self.device_free()?;
        let mut made = Vec::new();
        for _ in 0..n {
            let Some(sl) = self.fresh_state()? else { break };
            made.push(self.swap_state(sl)?);
            self.warm_graphs()?;
        }
        // The first one out is the session's own state: back in place, the others spare.
        while let Some(sl) = made.pop() {
            let s = self.swap_state(sl)?;
            self.release_state(s)?;
        }
        Ok(free0.saturating_sub(self.device_free()?))
    }

    /// Forget the request: zero every state, reset the PLE token history and the position.
    pub fn reset(&mut self) -> Result<()> {
        self.new_run();
        self.forget_kept();
        if let Some(d) = self.draft.as_mut() {
            d.drop_bank();
            d.clear_ring(&self.stream)?;
        }
        // KV-1: the K / V blocks go back to the pool; those mapped later read as zeros.
        self.trim_rows(0)?;
        let pooled = self.mem.is_some();
        for mix in self.gdn.iter_mut().chain(self.qsa.iter_mut()) {
            match mix {
                MixState::Gdn { conv, ssm } => {
                    conv.zero_async(&self.stream)?;
                    ssm.zero_async(&self.stream)?;
                }
                MixState::Qsa { kv, raw, bkeys } => {
                    if pooled {
                        kv.zero_scales_async(&self.stream)?;
                    } else {
                        kv.zero_async(&self.stream)?;
                    }
                    raw.zero_async(&self.stream)?;
                    bkeys.zero_async(&self.stream)?;
                }
            }
        }
        for c in &mut self.ple_conv {
            c.zero_async(&self.stream)?;
        }
        if let Some(MtpDraft { state: MixState::Qsa { kv, raw, bkeys }, has_carry, .. }) = self.mtp.as_mut() {
            kv.zero_async(&self.stream)?;
            raw.zero_async(&self.stream)?;
            bkeys.zero_async(&self.stream)?;
            *has_carry = false;
        }
        self.stream.synchronize()?;
        if let Some(m) = self.mtp.as_mut() {
            m.h2d_pending = false;
        }
        #[cfg(debug_assertions)]
        self.emb_tokens.clear();
        self.ple_history.fill(i64::from(self.w.spec.eos[0]));
        self.pos = 0;
        self.txn.reset();
        self.pending.clear();
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn fixed_and_checkpoint_buffers_are_carved_separately() {
        for fp8 in [true, false] {
            let shape = SlotShape { row: if fp8 { 256 } else { 512 }, layers: 2, fp8, kv: 11 * 256, scales: 11, raw: 65, bkeys: 1, gdn: vec![(1, 65)], ple: vec![64], ring: (2, 64) };
            let layout = PoolLayout::new(shape, 11, 1024, 3).unwrap();
            // 256-byte alignment per buffer, including the two scales per FP8 layer.
            let fixed = if fp8 { 4 } else { 3 };
            assert_eq!(layout.fixed_blocks, fixed);
            assert_eq!(layout.checkpoint_lens, [1, 65, 3, 3, 64, 64, 64]);
            assert_eq!(layout.checkpoint_blocks, 2);
            let regions = if fp8 { 3 } else { 6 };
            assert_eq!(layout.region, regions);
            assert_eq!(layout.mapped_rows(regions), 11);
            assert_eq!(layout.mapped_rows(1), if fp8 { 4 } else { 2 });
            assert_eq!(layout.need(0), (fixed + 2) * 1024);
            assert_eq!(layout.need(usize::MAX), (fixed + 2 + 4 * regions) * 1024);
            // Enabling the pool needs space for a second checkpoint at full context.
            let minimum = (fixed + 4 + 4 * regions) * 1024;
            assert!(layout.check_size(minimum - 1).is_err());
            assert!(layout.check_size(minimum).is_ok());
        }
    }

    #[test]
    fn each_key_and_value_region_rounds_up_before_summing() {
        // KV-1 example: 4096 prefill rows, 30 GDN states, one PLE buffer and five draft layers.
        let cap = 206848;
        let shape = SlotShape {
            row: 512,
            layers: 10,
            fp8: true,
            kv: cap * 512,
            scales: cap * 2,
            raw: (4096 + 3) * 128,
            bkeys: cap / 4 * 128,
            gdn: vec![(3 * 8192, 32 * 128 * 128); 30],
            ple: vec![9 * 8192],
            ring: (2 * 5, 4096 * 2 * 128),
        };
        let layout = PoolLayout::new(shape, cap, 2 << 20, 384).unwrap();
        assert_eq!((layout.fixed_blocks, layout.checkpoint_blocks), (204, 52));
        // Growing across the first page boundary maps one block per region. Trimming releases the same spans.
        let spans: Vec<_> = layout.spans(layout.blocks(4096), layout.blocks(4097)).collect();
        assert_eq!(spans.len(), 20);
        assert_eq!(&spans[..3], &[(1, 1), (52, 1), (103, 1)]);
        assert_eq!(layout.spans(1, 51).last(), Some((970, 50)));
        assert_eq!(layout.fixed_at(), 1020);
        for (rows, mib) in [(0, 512), (1, 552), (4095, 552), (4096, 552), (4097, 592), (cap, 2552), (usize::MAX, 2552)] {
            assert_eq!(layout.need(rows), mib << 20);
        }
        for (side, now, ahead) in [(8192, 3696, 3816), (32768, 4176, 4296), (92160, 5376, 5496)] {
            let total = |extra: usize| layout.need(204800 + extra) + 2 * layout.need(side + extra);
            assert_eq!(total(0), now << 20);
            assert_eq!(total(4096), ahead << 20);
        }
    }
}
