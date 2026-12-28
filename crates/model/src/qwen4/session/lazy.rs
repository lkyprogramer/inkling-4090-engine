// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Rounds of several tokens whose state updates wait for the commit (`ASTRAL_Q4_LAZY`), also of several conversations.

use super::*;

/// KV-3 (`ASTRAL_Q4_LAZY=1`): verifies that never overwrite the recurrent state (GDN conv tails and recurrences, PLE conv histories) with
/// their own rows. A commit only notes how many rows were kept; the next verify makes their updates from this record before its own
/// rows, so a step takes no snapshot and a commit no restore and no second pass over the state. The operations and their order are
/// those of a snapshot, a verify and a [`CommitMode::StateOnly`] commit: the same bits. Whatever else reads the state calls
/// [`Session::settle`] first. State buffers reach the kernels as offsets from their state's base (in a table of the launch's rows), so the
/// graphs fit every state of the block pool.
pub(super) struct Lazy {
    pub(super) rows: Qwen4Rows,
    /// `ASTRAL_Q4_GDN_FUSE=1`: a GDN visit's conv and prep in one launch, its conv state updated by the recurrence's (the same bits).
    pub(super) gdn_fuse: bool,
    /// `ASTRAL_Q4_ATTN_FUSE=1`: the sparse attention, its merge and its gate in one launch (the same bits): its counters.
    pub(super) attn_fuse: Option<DeviceBuffer<u32>>,
    pub(super) tab: DeviceBuffer<u64>,
    tab_pin: PinnedBuffer<u64>,
    /// The rows of the last verify, and those of the next.
    pub(super) rec: [LazyRec; 2],
    pub(super) last: usize,
    /// Verifies recorded so far ([`Unmade`]).
    pub(super) nth: u64,
    /// The last merged verify in share order. Empty and already committed shares have no part.
    parts: [Option<VerifiedPart>; SEGS_MAX],
    /// Set while a lazy launch's kernels are launched or captured: conversations in the table.
    pub(super) run: Option<u32>,
    /// Keyed by (rows, 0 for [`Session::settle`]; the record written, or settled; conversations).
    pub(super) execs: Vec<((usize, usize, u32), astral_gpu::GraphExec)>,
    /// The PLE token history before the open step.
    history: Vec<i64>,
    pub(super) open: bool,
}

/// KV-3: the rows `k0 .. k0 + k` of record `nth` whose updates a state still lacks (k = 0: none). They must be made before the record after
/// the next one is written, which overwrites them: a state that comes too late is refused ([`Session::seg`]).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Unmade {
    pub(super) nth: u64,
    pub(super) k0: u32,
    pub(super) k: u32,
}

/// KV-3: one conversation in a merged verify ([`Session::verify_shares`]): its state (None: the session's own) and its anchor and drafts
/// (none: only the updates its state lacks are made).
pub struct Share<'a> {
    pub slot: Option<&'a mut StateSlot>,
    pub tokens: &'a [u32],
}

/// The address goes with the state across exchanges. Reusing it for another run or
/// overwriting the launch's taps invalidates the old share, even at the same position.
#[derive(Clone, Copy)]
struct ShareState {
    base: u64,
    run: RunId,
    launch: u64,
    pos: u32,
}

struct VerifiedPart {
    state: ShareState,
    row: usize,
    tokens: Vec<u32>,
    before: Vec<i64>,
}

/// KV-3: the inputs of the recurrent updates of a verify's rows, per GDN visit and per PLE visit in plan order.
pub(super) struct LazyRec {
    pub(super) gdn: Vec<LazyGdn>,
    pub(super) ple: Vec<DeviceBuffer<f32>>,
}

/// KV-3: a GDN visit's projections (`[rows][qkv + z]`, `[rows][2 vh]`), then its prepared rows (`[rows][qkv]`, beta, g).
pub(super) struct LazyGdn {
    pub(super) qkvz: DeviceBuffer<f32>,
    pub(super) ab: DeviceBuffer<f32>,
    pub(super) qkv: DeviceBuffer<f32>,
    pub(super) beta: DeviceBuffer<f32>,
    pub(super) g: DeviceBuffer<f32>,
}

impl LazyGdn {
    pub(super) fn rows(&self) -> GdnRows<'_, DeviceBuffer<f32>> {
        GdnRows { qkv: &self.qkv, beta: &self.beta, g: &self.g }
    }
}

impl Lazy {
    /// None without `ASTRAL_Q4_LAZY=1`.
    pub(super) fn from_env(ctx: &Arc<Context>, reg: &KernelRegistry, sp: &Qwen4Spec, plan: &ExecutionPlan, s: &Scratch, capacity: u32, kv8: bool, looped: bool) -> Result<Option<Self>> {
        let on = |k: &str| match astral_core::settings::var(k).as_deref() {
            Err(_) | Ok("0") => Ok(false),
            Ok("1") => Ok(true),
            Ok(v) => Err(bad(format!("{k}={v} (0 or 1)"))),
        };
        let (gdn_fuse, idx_fuse, attn_fuse) = (on("ASTRAL_Q4_GDN_FUSE")?, on("ASTRAL_Q4_IDX_FUSE")?, on("ASTRAL_Q4_ATTN_FUSE")?);
        if !on("ASTRAL_Q4_LAZY")? {
            return if gdn_fuse || idx_fuse || attn_fuse { Err(bad("ASTRAL_Q4_GDN_FUSE, _IDX_FUSE and _ATTN_FUSE need ASTRAL_Q4_LAZY=1".into())) } else { Ok(None) };
        }
        let (x, kb) = (idx_shape(sp, capacity), sp.qsa.block_topk());
        let nb = (capacity / sp.qsa.compress) as usize;
        if !kv8 || looped || s.lmax > ROWS_MAX || !Qwen4Rows::idx_ok(x, kb) || s.scores.len() < s.lmax * nb || s.kept.len() < Qwen4Rows::kept_rows(x, kb, s.lmax as u32) * kb as usize {
            return Err(bad(format!("ASTRAL_Q4_LAZY=1 needs ASTRAL_Q4_KV=fp8, the trunk plan, verifies of at most {ROWS_MAX} rows ({}) and room for their scores", s.lmax)));
        }
        let g = &sp.gdn;
        let (vh, qkvw) = (g.value_heads as usize, ((2 * g.key_heads + g.value_heads) * g.key_dim) as usize);
        let row = qkvw + (g.value_heads * g.value_dim) as usize;
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, ROWS_MAX * n);
        let count = |f: &dyn Fn(&Visit) -> bool| plan.visits.iter().filter(|v| f(v)).count();
        let (n_gdn, n_ple) = (count(&|v| v.kind == LayerKind::Gdn), count(&|v| v.ple_inject));
        let rec = || -> Result<LazyRec> {
            Ok(LazyRec {
                gdn: (0..n_gdn).map(|_| Ok(LazyGdn { qkvz: z(row)?, ab: z(2 * vh)?, qkv: z(qkvw)?, beta: z(vh)?, g: z(vh)? })).collect::<Result<_>>()?,
                ple: (0..n_ple).map(|_| z((sp.hidden * sp.hc.streams) as usize)).collect::<Result<_>>()?,
            })
        };
        let mut rows = Qwen4Rows::new(reg)?;
        if idx_fuse {
            rows.set_idx_fuse(Some((DeviceBuffer::zeroed(ctx, ROWS_MAX)?, IDX_SOLO)))?;
        }
        Ok(Some(Self {
            rows,
            gdn_fuse,
            attn_fuse: if attn_fuse { Some(DeviceBuffer::zeroed(ctx, ROWS_MAX * sp.qsa.heads as usize)?) } else { None },
            tab: DeviceBuffer::zeroed(ctx, TABLE_WORDS)?,
            tab_pin: PinnedBuffer::zeroed(ctx, TABLE_WORDS)?,
            rec: [rec()?, rec()?],
            last: 0,
            nth: 0,
            parts: Default::default(),
            run: None,
            execs: Vec::new(),
            history: Vec::new(),
            open: false,
        }))
    }
}

fn no_lazy() -> AstralError {
    bad("no lazy verify set up".into())
}

pub(super) fn idx_shape(sp: &Qwen4Spec, capacity: u32) -> IdxShape {
    let q = &sp.qsa;
    IdxShape { heads: q.index_heads, dim: q.index_head_dim, compress: q.compress, rotary: q.rotary_dim, theta: q.rope_theta as f32, eps: sp.rms_eps as f32, capacity }
}

/// KV-3: what a visit of a lazy verify needs: the kernels, the rows table, the state's base address, the conversations in the table, and
/// the visit's part of the record it writes and of the one before.
pub(super) struct LazyVisit<'a> {
    pub(super) k: &'a Qwen4Rows,
    pub(super) gdn_fuse: bool,
    pub(super) attn_fuse: Option<&'a DeviceBuffer<u32>>,
    pub(super) tab: &'a DeviceBuffer<u64>,
    pub(super) base: u64,
    pub(super) segs: u32,
    pub(super) gdn: Option<(&'a mut LazyGdn, &'a LazyGdn)>,
    pub(super) ple: Option<(&'a mut DeviceBuffer<f32>, &'a DeviceBuffer<f32>)>,
}

// Check the complete proposal, including rejected drafts, before consuming the step or its history.
fn commit_part(parts: &mut [Option<VerifiedPart>], i: usize, state: ShareState, txn: &mut StateTxn, tokens: &[u32], accepted: usize) -> Result<(usize, Commit, Vec<i64>)> {
    let part = parts.get_mut(i).and_then(Option::as_mut).ok_or_else(|| bad(format!("no uncommitted share {i} in the last merged verify")))?;
    let old = part.state;
    if old.base != state.base || !old.run.is(state.run) || old.launch != state.launch {
        return Err(bad(format!("share {i} belongs to another state or launch")));
    }
    if part.tokens != tokens || accepted >= tokens.len() {
        return Err(bad(format!("invalid proposal or acceptance of {accepted} drafts for share {i} ({} verified rows)", part.tokens.len())));
    }
    let step = astral_kvcache::Step { start: u64::from(old.pos), rows: tokens.len() as u64 };
    if txn.open_step() != Some(step) || u64::from(state.pos) != step.start + step.rows {
        return Err(bad(format!("share {i} no longer has its verified step")));
    }
    let commit = txn.commit(accepted as u64).map_err(txn_err)?;
    let result = (part.row, commit, std::mem::take(&mut part.before));
    parts[i] = None;
    Ok(result)
}

impl Session {
    /// KV-3: whether a verify started now is a lazy one ([`Lazy`]).
    pub(super) fn lazy_on(&self) -> bool {
        self.lazy.is_some() && self.commit_mode == CommitMode::StateOnly && self.fault == TxnFault::None && self.mtp.is_none() && self.lw.is_none()
    }

    /// KV-3: the address the state's buffers are offsets from.
    pub(super) fn state_base(&self) -> u64 {
        self.mem.as_ref().map_or(0, |m| m.range.base())
    }

    fn share_state(&self, slot: Option<&StateSlot>) -> ShareState {
        let (base, run, pos) = slot.map_or_else(|| (self.state_base(), self.run, self.pos), |s| (s.mem.range.base(), s.run, s.pos));
        ShareState { base, run, launch: self.taps_nth, pos }
    }

    /// KV-3: [`Session::verify_launch`] without a snapshot: the kept rows of the step before update the state first, the step's own do not.
    pub(super) fn verify_lazy_with(&mut self, tokens: &[u32], greedy: bool) -> Result<usize> {
        let t = tokens.len();
        if self.pos as usize + t > self.capacity as usize {
            return Err(bad(format!("verify of {t} tokens at {} (capacity {})", self.pos, self.capacity)));
        }
        if !self.reserve_rows(self.pos as usize + t)? {
            return Err(bad(format!("verify of {t} tokens at {}: the block pool has no room", self.pos)));
        }
        let step = self.txn.begin(t as u64 - 1).map_err(txn_err)?;
        // Cleared only when the launch completes: a failure past this point leaves the state undefined.
        self.poisoned = true;
        if step.start != u64::from(self.pos) {
            return Err(bad(format!("boundary {} but position {}", step.start, self.pos)));
        }
        self.pending.clear();
        self.pending.extend_from_slice(tokens);
        let history = self.ple_history.clone();
        self.feed(true, &mut [])?;
        self.taps_nth += 1;
        self.upload(tokens)?;
        let seg = self.seg(None, t as u32)?;
        let tab = rows_table(&[seg])?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.tab_pin.as_mut_slice()[..tab.len()].copy_from_slice(&tab);
        z.tab.copy_prefix_from_pinned_async(&z.tab_pin, tab.len(), &self.stream)?;
        let write = 1 - z.last;
        self.run_lazy((t, write, 1))?;
        self.cands_ahead(t)?;
        if greedy && self.gpu_greedy {
            self.enqueue_greedy_rows(t)?;
        }
        self.stream.synchronize()?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        (z.last, z.nth, z.open, z.history) = (write, z.nth + 1, true, history);
        self.unmade = Unmade::default();
        self.pos += t as u32;
        self.poisoned = false;
        Ok(t)
    }

    /// KV-3: ends the open lazy step at `start` plus the kept tokens `toks`: the state's updates are left to the next verify, the PLE
    /// token history is brought up to date.
    pub(super) fn keep_rows(&mut self, start: u64, toks: &[u32]) -> Result<()> {
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.open = false;
        self.unmade = Unmade { nth: z.nth, k0: 0, k: toks.len() as u32 };
        self.ple_history = std::mem::take(&mut z.history);
        if let Some(p) = self.w.layers.iter().find_map(|l| l.ple.as_ref()).filter(|_| !toks.is_empty()) {
            let t: Vec<i64> = toks.iter().map(|&x| i64::from(x)).collect();
            p.hash.ids(&mut self.ple_history, &t);
        }
        self.pos = u32::try_from(start).map_err(|_| bad(format!("boundary {start}")))? + toks.len() as u32;
        Ok(())
    }

    /// Drops every captured graph (of this state; KV-3: and those shared by all states).
    pub(super) fn clear_graphs(&mut self) {
        self.graph.execs.clear();
        if let Some(z) = self.lazy.as_mut() {
            z.execs.clear();
        }
    }

    pub(super) fn forget_kept(&mut self) {
        (self.unmade, self.unfed) = (Unmade::default(), Unmade::default());
        if let Some(z) = self.lazy.as_mut() {
            z.open = false;
        }
    }

    /// KV-3: the table entry of a state (None: the session's own) with `n` new rows and the updates it lacks. Refused when their record is
    /// gone.
    fn seg(&self, slot: Option<&StateSlot>, n: u32) -> Result<Seg> {
        let (base, pos, u) = slot.map_or_else(|| (self.state_base(), self.pos, self.unmade), |s| (s.mem.range.base(), s.pos, s.unmade));
        let nth = self.lazy.as_ref().map_or(0, |z| z.nth);
        if u.k > 0 && u.nth != nth {
            return Err(bad(format!("the updates of {} rows at {pos} are in record {}, the last is {nth}: the state is lost", u.k, u.nth)));
        }
        Ok(Seg { base, pos, n, k0: u.k0, k: u.k })
    }

    /// KV-3: makes the state updates the last commit left to the next verify. A no-op without any.
    pub fn settle(&mut self) -> Result<()> {
        self.feed(true, &mut [])?;
        if self.unmade.k == 0 {
            return Ok(());
        }
        let seg = self.seg(None, 0)?;
        let was = std::mem::replace(&mut self.poisoned, true);
        self.settle_segs(&[seg], 1)?;
        self.unmade = Unmade::default();
        self.poisoned = was;
        Ok(())
    }

    fn settle_segs(&mut self, segs: &[Seg], n: u32) -> Result<()> {
        let tab = rows_table(segs)?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.tab_pin.as_mut_slice()[..tab.len()].copy_from_slice(&tab);
        z.tab.copy_prefix_from_pinned_async(&z.tab_pin, tab.len(), &self.stream)?;
        let last = z.last;
        self.run_lazy((0, last, n))?;
        self.stream.synchronize()
    }

    /// KV-3: [`Session::settle`] for states the session does not run on (before a verify that is not theirs, or before one is copied or
    /// given up to another use). Nothing is launched when none lacks updates.
    pub fn settle_slots(&mut self, slots: &mut [&mut StateSlot]) -> Result<()> {
        self.feed(false, slots)?;
        for some in slots.chunks_mut(SEGS_MAX) {
            let segs = some.iter().filter(|s| s.unmade.k > 0).map(|s| self.seg(Some(&**s), 0)).collect::<Result<Vec<_>>>()?;
            if !segs.is_empty() {
                self.settle_segs(&segs, SEGS_MAX as u32)?;
                some.iter_mut().for_each(|s| s.unmade = Unmade::default());
            }
        }
        Ok(())
    }

    /// KV-3: the context rows the draft's rings lack, of the session's own state (None) and of `slots`: row i of the taps to its place.
    fn feed_table(&self, slots: &[Option<&StateSlot>]) -> Result<Vec<DraftRow>> {
        let mut t = vec![DraftRow::default(); ROWS_MAX];
        for s in slots {
            let (base, pos, u) = s.map_or_else(|| (self.state_base(), self.pos, self.unfed), |s| (s.mem.range.base(), s.pos, s.unfed));
            if u.k == 0 {
                continue;
            }
            if u.nth != self.taps_nth || u.k > pos || (u.k0 + u.k) as usize > ROWS_MAX {
                return Err(bad(format!("{} context rows before {pos} are of launch {}, the last is {}: the draft's context is lost", u.k, u.nth, self.taps_nth)));
            }
            for j in 0..u.k {
                t[(u.k0 + j) as usize] = DraftRow { base, pos: pos - u.k + j, first: 0 };
            }
        }
        Ok(t)
    }

    /// KV-3: writes the context rows that those of `slots` lack, and with `own` the session's own ring. Nothing is launched when none does.
    pub(super) fn feed(&mut self, own: bool, slots: &mut [&mut StateSlot]) -> Result<()> {
        if !(own && self.unfed.k > 0) && slots.iter().all(|s| s.unfed.k == 0) {
            return Ok(());
        }
        let of: Vec<Option<&StateSlot>> = own.then_some(None).into_iter().chain(slots.iter().map(|s| Some(&**s))).collect();
        let t = self.feed_table(&of)?;
        let (d, tp) = (self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?, self.taps.as_ref().ok_or_else(|| bad("no taps".into()))?);
        d.feed_rows(&self.ops.gemv, &self.stream, &tp.cat, &t)?;
        if own {
            self.unfed = Unmade::default();
        }
        slots.iter_mut().for_each(|s| s.unfed = Unmade::default());
        Ok(())
    }

    /// KV-3: whether one proposal serves several conversations ([`Session::propose_shares`]).
    pub fn proposes_shares(&self) -> bool {
        self.dlazy
    }

    /// ASTRAL_Q4_DRAFT_TEMP: [`Session::propose`] with the drafts drawn as `draw` says (needs [`Session::proposes_shares`]).
    pub fn propose_drawn(&mut self, anchor: u32, draw: Draw) -> Result<Guess> {
        let r = self.propose_shares(&mut [Share { slot: None, tokens: &[anchor] }], &[ROWS_MAX], &[draw])?;
        Ok(r.into_iter().next().unwrap_or_default())
    }

    /// KV-3: the drafts after the anchor (its one token) of every share whose `rows` are at least 2, that many less one, drawn as its
    /// `draws` says; one launch for all of them. Every state whose ring lacks context rows must be among the shares.
    pub fn propose_shares(&mut self, shares: &mut [Share<'_>], rows: &[usize], draws: &[Draw]) -> Result<Vec<Guess>> {
        self.usable()?;
        let mut out = vec![Guess::default(); shares.len()];
        let (mut asks, mut whose) = (Vec::new(), Vec::new());
        for (i, (s, &n)) in shares.iter().zip(rows).enumerate().filter(|&(_, (_, &n))| n > 1) {
            let (base, pos, open) = s.slot.as_ref().map_or_else(|| (self.state_base(), self.pos, self.txn.open_step()), |l| (l.mem.range.base(), l.pos, l.txn.open_step()));
            let (&[anchor, ..], None) = (s.tokens, open) else { return Err(bad("a proposal without an anchor or inside a speculative step".into())) };
            asks.push(Ask { base, pos, anchor, row: self.embed_row(anchor)?, n, draw: draws.get(i).copied().unwrap_or_default() });
            whose.push(i);
        }
        if asks.is_empty() {
            return Ok(out);
        }
        let feed = self.feed_table(&shares.iter().map(|s| s.slot.as_deref()).collect::<Vec<_>>())?;
        let (d, tp) = (self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?, self.taps.as_ref().ok_or_else(|| bad("no taps".into()))?);
        let r = d.propose_rows(&self.ops.gemv, &self.stream, &self.w.lm_head, &tp.cat, &asks, &feed)?;
        for s in shares.iter_mut() {
            *s.slot.as_deref_mut().map_or(&mut self.unfed, |l| &mut l.unfed) = Unmade::default();
        }
        for (i, r) in whose.into_iter().zip(r) {
            out[i] = r;
        }
        Ok(out)
    }

    /// KV-3: [`StateSlot::lacks`] of the session's own state.
    pub fn lacks(&self) -> bool {
        self.unmade.k > 0 || self.unfed.k > 0
    }

    /// KV-3: whether several conversations' rows can go into one verify ([`Session::verify_shares`]).
    pub fn merges(&self) -> bool {
        self.lazy_on() && self.kvp.is_some()
    }

    /// KV-3: [`Session::propose`] on the state in `slot` (None: the session's own), and the draft's chance that each token and those before
    /// it are all right.
    pub fn propose_for(&mut self, slot: Option<&mut StateSlot>, anchor: u32) -> Result<(Vec<u32>, Vec<f32>)> {
        let Some(sl) = slot else {
            let d = self.propose(anchor, None)?;
            let c = self.draft.as_ref().map_or(Ok(Vec::new()), |g| g.chances(d.len()))?;
            return Ok((d, c));
        };
        if self.dlazy || sl.txn.open_step().is_some() {
            return Err(bad("propose for another state inside a speculative step, or beside propose_shares".into()));
        }
        let row = self.embed_row(anchor)?;
        let d = self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?;
        d.exchange(&mut sl.ring, &mut sl.draft_graph);
        let r = d.propose(&self.ops.gemv, &self.stream, &self.w.lm_head, &row, anchor, sl.pos, None).and_then(|t| d.chances(t.len()).map(|c| (t, c)));
        d.exchange(&mut sl.ring, &mut sl.draft_graph);
        r
    }

    /// KV-3: one verify of the rows of several conversations (at most lmax in all), each at its own boundary: opens a step in every one
    /// that has tokens and returns the number of rows; the logits rows follow the shares' order. A row's result can differ in the last
    /// digits from the one it has alone: some kernels are chosen by the number of rows. Every state that lacks updates of the last verify
    /// must be among the shares or settled before. After a failure the states of all shares are undefined ([`Session::reset`] each).
    pub fn verify_shares(&mut self, shares: &mut [Share<'_>]) -> Result<usize> {
        let result = self.verify_shares_with(shares, false);
        self.finish_share_verify(result)
    }

    /// [`Session::verify_shares`] and [`Session::choices`] for all its rows. The GPU copy shares the verify's wait.
    /// This returns owned choices in share order, leaving the logits and any requested sampling candidates available.
    pub fn verify_shares_greedy(&mut self, shares: &mut [Share<'_>]) -> Result<Vec<u32>> {
        let result = self.verify_shares_with(shares, self.gpu_greedy).and_then(|rows| {
            if !self.gpu_greedy {
                return self.greedy_rows(rows);
            }
            Ok(self.pin.choice.as_slice()[..rows].iter().map(|&c| c as u32).collect())
        });
        self.finish_share_verify(result)
    }

    fn finish_share_verify<T>(&mut self, result: Result<T>) -> Result<T> {
        // A failure before selection leaves the request pending, one after it can leave a result marked ready.
        if result.is_err() {
            self.s.cand_ask = None;
            self.drop_cands();
        }
        result
    }

    fn verify_shares_with(&mut self, shares: &mut [Share<'_>], greedy: bool) -> Result<usize> {
        self.share_reads.fill((0, 0.0, 0.0));
        self.usable()?;
        let rows: usize = shares.iter().map(|s| s.tokens.len()).sum();
        if !self.merges() || rows == 0 || rows > self.s.lmax || shares.len() > SEGS_MAX || shares.iter().filter(|s| s.slot.is_none()).count() > 1 {
            return Err(bad(format!("a merged verify of {rows} rows of {} conversations", shares.len())));
        }
        if self.lacks() && shares.iter().all(|s| s.slot.is_some()) {
            return Err(bad("a merged verify that would write over the updates the session's own state lacks".into()));
        }
        for s in shares.iter_mut().filter(|s| !s.tokens.is_empty()) {
            let t = s.tokens.len();
            let (pos, txn) = s.slot.as_ref().map_or((self.pos, &self.txn), |l| (l.pos, &l.txn));
            let end = pos as usize + t;
            if end > self.capacity as usize || txn.open_step().is_some() || txn.committed() != u64::from(pos) {
                return Err(bad(format!("a merged verify of {t} tokens at {pos}, boundary {} (capacity {})", txn.committed(), self.capacity)));
            }
            let room = match s.slot.as_deref_mut() {
                Some(l) => self.reserve_slot_rows(l, end)?,
                None => self.reserve_rows(end)?,
            };
            if !room {
                return Err(bad(format!("a merged verify of {t} tokens at {pos}: the block pool has no room")));
            }
        }
        self.feed(shares.iter().any(|s| s.slot.is_none()), &mut shares.iter_mut().filter_map(|s| s.slot.as_deref_mut()).collect::<Vec<_>>())?;
        self.taps_nth += 1;
        let segs = shares.iter().map(|s| self.seg(s.slot.as_deref(), s.tokens.len() as u32)).collect::<Result<Vec<_>>>()?;
        // The inputs of all rows; each conversation's PLE history moves with its own tokens.
        let (mut emb, mut ple, mut after) = (Vec::new(), Vec::new(), Vec::new());
        let mut parts: [Option<VerifiedPart>; SEGS_MAX] = Default::default();
        let mut r0 = 0;
        for (index, s) in shares.iter().enumerate() {
            let before = s.slot.as_ref().map_or(&self.ple_history, |l| &l.ple_history);
            let t = s.tokens.len();
            if t > 0 {
                let st = self.prepare(s.tokens, before)?;
                self.share_reads[index] = take_host_rows();
                emb.extend_from_slice(&st.emb);
                ple.extend_from_slice(st.ple.as_deref().unwrap_or_default());
                after.push(st.hist_out);
                parts[index] = Some(VerifiedPart { state: self.share_state(s.slot.as_deref()), row: r0, tokens: st.tokens, before: st.hist_in });
            } else {
                after.push(before.clone());
            }
            r0 += t;
        }
        self.drop_cands();
        // From here a failure leaves the states undefined: their steps stay open, the session's own is poisoned.
        let own = shares.iter().any(|s| s.slot.is_none());
        self.poisoned = own;
        for (s, hist) in shares.iter_mut().zip(after) {
            let Share { slot, tokens } = s;
            let (txn, pos, history, unmade) = match slot.as_deref_mut() {
                Some(l) => (&mut l.txn, &mut l.pos, &mut l.ple_history, &mut l.unmade),
                None => (&mut self.txn, &mut self.pos, &mut self.ple_history, &mut self.unmade),
            };
            if !tokens.is_empty() {
                txn.begin(tokens.len() as u64 - 1).map_err(txn_err)?;
            }
            *pos += tokens.len() as u32;
            (*history, *unmade) = (hist, Unmade::default());
        }
        let write = 1 - self.lazy.as_ref().ok_or_else(no_lazy)?.last;
        let queued = self.enqueue_share_rows(&emb, &ple, &segs, rows, write, greedy);
        // Even a failed enqueue can leave the stream using the pinned inputs, candidates or choices.
        self.stream.synchronize()?;
        queued?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        (z.last, z.nth, z.parts) = (write, z.nth + 1, parts);
        self.poisoned = false;
        Ok(rows)
    }

    /// KV-3: [`Session::commit`] of the step share `i` of the last merged verify opened: its anchor and first `accepted` drafts stay.
    /// Commit the latest round's shares once each, in any order, with the original index, state and complete token sequence.
    /// Indices are reused each round. A retry from an older round with the same inputs cannot be distinguished from a new commit.
    pub fn commit_share(&mut self, i: usize, share: &mut Share<'_>, accepted: usize) -> Result<Commit> {
        self.usable()?;
        let state = self.share_state(share.slot.as_deref());
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        let nth = z.nth;
        let toks = share.tokens;
        let (txn, pos, hist, unmade, unfed) = match share.slot.as_deref_mut() {
            Some(l) => (&mut l.txn, &mut l.pos, &mut l.ple_history, &mut l.unmade, &mut l.unfed),
            None => (&mut self.txn, &mut self.pos, &mut self.ple_history, &mut self.unmade, &mut self.unfed),
        };
        let (r0, c, history) = commit_part(&mut z.parts, i, state, txn, toks, accepted)?;
        let n = accepted + 1;
        *hist = history;
        if let Some(p) = self.w.layers.iter().find_map(|l| l.ple.as_ref()) {
            let ids: Vec<i64> = toks[..n].iter().map(|&x| i64::from(x)).collect();
            p.hash.ids(hist, &ids);
        }
        *pos = u32::try_from(c.committed).map_err(|_| bad(format!("boundary {}", c.committed)))?;
        *unmade = Unmade { nth, k0: r0 as u32, k: n as u32 };
        if self.dlazy {
            *unfed = Unmade { nth: self.taps_nth, ..*unmade };
            return Ok(c);
        }
        let (d, tp) = (self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?, self.taps.as_ref().ok_or_else(|| bad("no taps".into()))?);
        let at = c.committed_before as u32;
        match share.slot.as_deref_mut() {
            Some(l) => {
                d.exchange(&mut l.ring, &mut l.draft_graph);
                let r = d.ingest_rows(&self.ops.gemv, &self.stream, &tp.cat, r0, n, at);
                d.exchange(&mut l.ring, &mut l.draft_graph);
                r?;
            }
            None => d.ingest_rows(&self.ops.gemv, &self.stream, &tp.cat, r0, n, at)?,
        }
        Ok(c)
    }

    /// KV-3: the greedy choices of the last verify's first `rows` rows ([`Session::verify_shares`]).
    pub fn choices(&mut self, rows: usize) -> Result<Vec<u32>> {
        self.greedy_rows(rows)
    }

    fn enqueue_share_rows(&mut self, emb: &[u16], ple: &[u8], segs: &[Seg], rows: usize, write: usize, greedy: bool) -> Result<()> {
        let tab = rows_table(segs)?;
        self.pin.emb.as_mut_slice()[..emb.len()].copy_from_slice(emb);
        self.s.emb.copy_prefix_from_pinned_async(&self.pin.emb, emb.len(), &self.stream)?;
        if !ple.is_empty() {
            self.pin.ple.as_mut_slice()[..ple.len()].copy_from_slice(ple);
            self.s.ple_rows.copy_prefix_from_pinned_async(&self.pin.ple, ple.len(), &self.stream)?;
        }
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.tab_pin.as_mut_slice()[..tab.len()].copy_from_slice(&tab);
        z.tab.copy_prefix_from_pinned_async(&z.tab_pin, tab.len(), &self.stream)?;
        self.run_lazy((rows, write, SEGS_MAX as u32))?;
        // Outside the captured graph, in the same order for graph replay and eager launches.
        self.cands_ahead(rows)?;
        if greedy {
            self.enqueue_greedy_rows(rows)?;
        }
        Ok(())
    }

    /// KV-3: the kernels of `key` (see [`Lazy::execs`]) on the session's stream, from its graph when graphs are on.
    fn run_lazy(&mut self, key: (usize, usize, u32)) -> Result<()> {
        if self.graph.level > 1 && !self.lazy.as_ref().is_some_and(|z| z.execs.iter().any(|(k, _)| *k == key)) {
            self.capture_lazy(key)?;
        }
        let z = self.lazy.as_ref().ok_or_else(no_lazy)?;
        match z.execs.iter().find(|(k, _)| *k == key) {
            Some((_, g)) => {
                g.launch(&self.stream)?;
                self.graph.replays += 1;
                Ok(())
            }
            None => self.lazy_kernels(key),
        }
    }

    pub(super) fn capture_lazy(&mut self, key: (usize, usize, u32)) -> Result<()> {
        self.stream.begin_capture()?;
        let body = self.lazy_kernels(key);
        let end = self.stream.end_capture();
        match (body.and(end), self.lazy.as_mut()) {
            (Ok(g), Some(z)) => z.execs.push((key, g)),
            (Err(e), _) => {
                eprintln!("qwen4: graph capture of a lazy verify of {} rows failed, launching eagerly from now on: {e}", key.0);
                self.graph.level = 0;
            }
            _ => {}
        }
        Ok(())
    }

    fn lazy_kernels(&mut self, (t, write, segs): (usize, usize, u32)) -> Result<()> {
        if t == 0 {
            return self.settle_kernels(write, segs);
        }
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.run = Some(segs);
        let last = std::mem::replace(&mut z.last, 1 - write);
        let r = self.launch_kernels(t, t, None, None, None, false);
        if let Some(z) = self.lazy.as_mut() {
            (z.run, z.last) = (None, last);
        }
        r
    }

    /// KV-3: the recurrent updates of the kept rows of record `last` alone, in plan order.
    fn settle_kernels(&mut self, last: usize, segs: u32) -> Result<()> {
        let base = self.state_base();
        let Session { w, stream, plan, gdn, ple_conv, s, lazy, .. } = self;
        let z = lazy.as_ref().ok_or_else(no_lazy)?;
        let (sp, rec) = (&w.spec, &z.rec[last]);
        let g = &sp.gdn;
        let qkvw = ((2 * g.key_heads + g.value_heads) * g.key_dim) as usize;
        let row = qkvw + (g.value_heads * g.value_dim) as usize;
        let (mut gi, mut pi) = (0, 0);
        for v in &plan.visits {
            if v.ple_inject {
                let hist = (sp.ple.conv_kernel - 1) * sp.ple.dilation;
                z.rows.ple_conv_state(stream, &rec.ple[pi], &z.tab, StateOff::of(&ple_conv[pi], base)?, sp.hidden * sp.hc.streams, hist, segs)?;
                pi += 1;
            }
            if let MixState::Gdn { conv, ssm } = &gdn[if v.kind == LayerKind::Gdn { v.state_slot as usize } else { continue }] {
                let r = &rec.gdn[gi];
                gi += 1;
                z.rows.conv_state(stream, &r.qkvz, row, &z.tab, StateOff::of(conv, base)?, qkvw as u32, segs)?;
                z.rows.gdn_recur(stream, &r.rows(), &r.rows(), qkvw, &z.tab, StateOff::of(ssm, base)?, &mut s.core, g.key_heads, g.value_heads, 0, segs, None)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod share_tests {
    use super::*;

    fn member() -> ShareState {
        ShareState { base: 1024, run: RunId::of(1), launch: 23, pos: 10 }
    }

    fn open(start: u32, rows: usize) -> StateTxn {
        let mut txn = StateTxn::new(u64::from(u32::MAX));
        txn.advance(u64::from(start)).unwrap();
        txn.begin(rows as u64 - 1).unwrap();
        txn
    }

    #[test]
    fn single_commit_and_rollback_leave_a_merged_step_open_for_retry() {
        let old = member();
        let state = ShareState { pos: old.pos + 3, ..old };
        let tokens = [1, 2, 3];
        let mut parts = [Some(VerifiedPart { state: old, row: 0, tokens: tokens.to_vec(), before: vec![7] })];
        let mut txn = open(old.pos, tokens.len());
        let mut single = txn.clone();
        let mut cancelled = txn.clone();
        assert!(single_txn(&mut txn, 0).and_then(|t| t.commit(2).map_err(txn_err)).is_err());
        assert!(single_txn(&mut txn, 0).and_then(|t| t.rollback().map_err(txn_err)).is_err());
        assert_eq!((txn.committed(), txn.open_step()), (single.committed(), single.open_step()));
        assert_eq!(single_txn(&mut cancelled, tokens.len()).unwrap().rollback().unwrap(), txn.open_step().unwrap());
        let expected = single_txn(&mut single, tokens.len()).unwrap().commit(2).unwrap();
        assert_eq!(commit_part(&mut parts, 0, state, &mut txn, &tokens, 2).unwrap(), (0, expected, vec![7]));
    }

    #[test]
    fn failed_share_commit_preserves_history_for_retry() {
        let old = member();
        let state = ShareState { pos: old.pos + 3, ..old };
        let tokens = [1, 2, 3];
        let mut parts = [Some(VerifiedPart { state: old, row: 3, tokens: tokens.to_vec(), before: vec![7, 8] })];
        for mut wrong in [StateTxn::new(16), open(old.pos - 1, 3), open(old.pos, 2)] {
            let before = (wrong.committed(), wrong.open_step());
            assert!(commit_part(&mut parts, 0, state, &mut wrong, &tokens, 1).is_err());
            assert_eq!((wrong.committed(), wrong.open_step()), before);
        }
        let mut txn = open(old.pos, 3);
        let mut direct = txn.clone();
        assert!(commit_part(&mut parts, 0, state, &mut txn, &tokens[..2], 1).is_err());
        assert!(commit_part(&mut parts, 0, state, &mut txn, &tokens, 3).is_err());
        assert_eq!(txn.open_step(), direct.open_step());
        let mut duplicate = direct.clone();
        assert_eq!(commit_part(&mut parts, 0, state, &mut txn, &tokens, 1).unwrap(), (3, direct.commit(1).unwrap(), vec![7, 8]));
        assert!(commit_part(&mut parts, 0, state, &mut duplicate, &tokens, 1).is_err());
        assert_eq!(duplicate.committed(), u64::from(old.pos));
        assert!(duplicate.open_step().is_some());
    }

    #[test]
    fn identical_proposals_stay_with_their_own_rows_and_history_in_reverse_commit_order() {
        let a = member();
        let b = ShareState { base: 2048, run: RunId::of(2), ..a };
        let tokens = [10, 20, 30, 40];
        let mut parts = [Some(VerifiedPart { state: a, row: 0, tokens: tokens.to_vec(), before: vec![4] }), None, Some(VerifiedPart { state: b, row: 4, tokens: tokens.to_vec(), before: vec![9] })];
        let mut ta = open(a.pos, 4);
        let mut tb = open(b.pos, 4);
        let a = ShareState { pos: a.pos + 4, ..a };
        let b = ShareState { pos: b.pos + 4, ..b };
        for i in [0, 1, parts.len()] {
            assert!(commit_part(&mut parts, i, b, &mut tb, &tokens, 1).is_err());
        }
        for wrong in [ShareState { base: a.base, ..b }, ShareState { run: a.run, ..b }, ShareState { launch: b.launch + 1, ..b }, ShareState { pos: b.pos - 1, ..b }] {
            assert!(commit_part(&mut parts, 2, wrong, &mut tb, &tokens, 1).is_err());
        }
        for j in 0..tokens.len() {
            let mut altered = tokens;
            altered[j] += 1;
            assert!(commit_part(&mut parts, 2, b, &mut tb, &altered, 1).is_err());
        }
        assert_eq!(tb.open_step(), ta.open_step());
        let (row, c, history) = commit_part(&mut parts, 2, b, &mut tb, &tokens, 1).unwrap();
        assert_eq!((row, c.committed, history), (4, 12, vec![9]));
        let (row, c, history) = commit_part(&mut parts, 0, a, &mut ta, &tokens, 3).unwrap();
        assert_eq!((row, c.committed, history), (0, 14, vec![4]));
    }

    #[test]
    fn every_accepted_prefix_fits_the_verified_boundary_even_with_empty_history() {
        for rows in 1..=ROWS_MAX {
            let old = ShareState { pos: u32::MAX - rows as u32, ..member() };
            let state = ShareState { pos: u32::MAX, ..old };
            let tokens = vec![42; rows];
            for accepted in 0..rows {
                let mut txn = open(old.pos, rows);
                let mut parts = [Some(VerifiedPart { state: old, row: 0, tokens: tokens.clone(), before: Vec::new() })];
                let (_, c, history) = commit_part(&mut parts, 0, state, &mut txn, &tokens, accepted).unwrap();
                assert_eq!(c.committed, u64::from(old.pos) + 1 + accepted as u64);
                assert_eq!(c.discard_end, u64::from(u32::MAX));
                assert!(history.is_empty() && txn.open_step().is_none() && parts[0].is_none());
            }
        }
    }
}
