// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The drafts a session proposes from: DFlash2 and the native MTP block.

use super::*;
use crate::qwen4::draft_ref::DraftSpec;

/// Host-testable slice and position plan for [`Session::feed_mtp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MtpFeedPlan {
    pub(super) rows: usize,
    pub(super) emb_start_row: usize,
    pub(super) pos: u32,
}

pub(super) fn mtp_feed_plan(has_carry: bool, pos: u32, n: usize) -> Result<MtpFeedPlan> {
    if has_carry {
        let p0 = pos.checked_sub(1).ok_or_else(|| bad("MTP carry at position 0".into()))?;
        Ok(MtpFeedPlan { rows: n, emb_start_row: 0, pos: p0 })
    } else if pos == 0 {
        Ok(MtpFeedPlan { rows: n - 1, emb_start_row: 1, pos: 0 })
    } else {
        Err(bad(format!("MTP feed at {pos} without a carry")))
    }
}

/// Source of the BF16 embedding rows consumed by [`Session::mtp_run`].
enum MtpEmb<'a> {
    /// Reuse `tokens.len()` rows already resident in `self.s.emb` starting at `start_row`.
    Device { start_row: usize, tokens: &'a [u32] },
    /// Gather one draft token's row into `MtpDraft::pin_emb` and upload asynchronously to `MtpDraft::emb1`.
    Single(u32),
}

/// The plan used at attachment and by offline preflight. Each feature must be produced
/// exactly once and in FC column order, without changing any weight visit or state slot.
pub(super) fn draft_plan(s: &Qwen4Spec, trunk: &ExecutionPlan, draft: &DraftSpec) -> Result<ExecutionPlan> {
    let dt = draft.taps(TapStyle::NextAttnInput);
    let plan = ExecutionPlan::trunk(s, Some(&dt)).map_err(bad)?;
    let bare = |v: &Visit| Visit { tap: None, ..*v };
    let visits = dt.tap_layer_ids();
    let writes = plan.tap_writes(s.hidden as usize);
    if plan.visits.iter().map(bare).ne(trunk.visits.iter().map(bare))
        || writes.len() != visits.len()
        || writes.iter().enumerate().any(|(i, w)| w.point != TapPoint::AttnInput || w.slot as usize != i || w.visit != visits[i])
    {
        return Err(bad("the draft's plan differs from the session's beyond one attention-input tap per feature".into()));
    }
    Ok(plan)
}

impl Session {
    /// Q4-13: loads the DFlash2 draft in `dir` (on the trunk plan, before the first token).
    /// The draft takes the committed tokens' taps, subject to the prefill tail policy.
    /// Returns the bytes the draft holds on the device (weights, context ring and buffers, taps).
    pub fn attach_draft(&mut self, dir: &Path) -> Result<u64> {
        self.attach_draft_with(dir, true)
    }

    /// [`Session::attach_draft`]; `own_ring` false (KV-1): the draft's context ring comes with [`Session::enable_pool`], which must
    /// follow before the first token.
    pub fn attach_draft_with(&mut self, dir: &Path, own_ring: bool) -> Result<u64> {
        // Q4-20: graphs captured before hold no taps for the draft.
        self.clear_graphs();
        if self.lw.is_some() || self.draft.is_some() {
            return Err(bad("a draft needs the trunk plan and attaches once".into()));
        }
        if self.pos != 0 || self.txn.committed() != 0 {
            return Err(bad("attach the draft before the first token".into()));
        }
        let h = self.w.spec.hidden as usize;
        // Q4-17f: with the weight arena (ASTRAL_Q4_ARENA=1) the draft's weights, ring, buffers and tap buffer are carved
        // from one more VMM range, as the trunk's weights are; the draft launches the trunk's kernel modules.
        let scope = if self.w.arena.is_some() { Some(self.ctx.bump_scope(self.ctx.mem_info()?.1)?) } else { None };
        let mut d = GpuDraft::open(&self.ctx, &self.reg, dir, h, self.w.lm_head.n, self.s.tmax, own_ring, &|t| self.embed_row(t))?;
        // L1 (v3.0.422, default off): ASTRAL_Q4_DRAFT_VOCAB=<file of token ids> proposes from those LM head rows only.
        if let Some(ids) = self.w.draft_ids.as_deref() {
            d.set_vocab(&self.ctx, &self.w.lm_head, ids)?;
            eprintln!("qwen4 draft: proposing from {} of {} LM head rows", d.vocab_rows().unwrap_or(0), self.w.lm_head.n);
        }
        if self.s.lmax < d.spec.block {
            return Err(bad(format!("lmax {} below the draft block {}", self.s.lmax, d.spec.block)));
        }
        let plan = draft_plan(&self.w.spec, &self.plan, &d.spec)?;
        let stride = d.spec.target_layer_ids.len() * h;
        let cat = DeviceBuffer::zeroed(&self.ctx, self.s.tmax * stride)?;
        d.arena = scope.map(astral_gpu::BumpScope::finish).transpose()?;
        let bytes = d.weight_bytes + d.state_bytes + cat.bytes() as u64;
        self.plan = plan;
        self.taps = Some(Taps { cat, stride });
        self.draft = Some(d);
        Ok(bytes)
    }

    /// The attached draft (Q4-13).
    pub fn draft(&self) -> Option<&GpuDraft> {
        self.draft.as_ref()
    }

    /// The target's raw embedding row of `token` (BF16, widened).
    pub fn embed_row(&self, token: u32) -> Result<Vec<f32>> {
        let s = &self.w.spec;
        if token >= s.vocab {
            return Err(bad(format!("token {token} outside the vocabulary")));
        }
        let h = s.hidden as usize;
        let f = |b: &[u8]| b.as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)).collect();
        if let Some(r) = self.row_maps.as_ref().and_then(|m| m.row(m.emb, token as usize * 2 * h, 2 * h)) {
            return Ok(f(r));
        }
        let mut b = vec![0u8; 2 * h];
        self.w.set.read_located(&self.w.emb_loc, u64::from(token) * 2 * h as u64, &mut b)?;
        Ok(f(&b))
    }

    /// Q4-13M: attaches the native MTP draft (on the trunk plan, without a DFlash2 draft, before the first token):
    /// loads `mtp.*` (the routed experts quantised to NVFP4), allocates its QSA state for the session's capacity and
    /// its buffers. `norm` picks the hidden norm, `depth` the most drafts a round may ask for (`lmax` must take
    /// anchor + drafts). Returns the device bytes (weights, state, buffers).
    pub fn attach_mtp(&mut self, norm: HNorm, depth: usize) -> Result<u64> {
        // Q4-20: graphs captured before hold no taps for the draft.
        self.clear_graphs();
        if self.lw.is_some() || self.draft.is_some() || self.mtp.is_some() {
            return Err(bad("the MTP draft needs the trunk plan, no other draft, and attaches once".into()));
        }
        if self.pos != 0 || self.txn.committed() != 0 {
            return Err(bad("attach the MTP draft before the first token".into()));
        }
        if depth == 0 || self.s.lmax < depth + 1 {
            return Err(bad(format!("MTP depth {depth}: needs 1..={} (lmax - 1)", self.s.lmax.saturating_sub(1))));
        }
        let sp = self.w.spec.clone();
        let mut l = Load {
            set: &self.w.set,
            ctx: &self.ctx,
            bytes: 0,
            dense_q8: false,
            dense_keep: Vec::new(),
            dense_low: Vec::new(),
            dense_low_max: 31,
            dense_q6: false,
            q6_max: 0,
            experts_gguf: None,
            hc_q8: false,
            overlay: None,
            overlaid: Default::default(),
        };
        let w = MtpWeights::load(&mut l, &sp)?;
        let q = &sp.qsa;
        let (h, st) = (sp.hidden as usize, sp.hc.streams as usize);
        let (sh, t, c) = (h * st, self.s.tmax, q.compress);
        let ring = indexer_ring_rows(u64::from(self.capacity), t as u64, u64::from(c)) as usize;
        let nbmax = (self.capacity / c) as usize;
        let (kvh, hd, idim) = (q.kv_heads as usize, q.head_dim as usize, q.index_head_dim as usize);
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(&self.ctx, n.max(1));
        let bkey_len = if self.idx_k16 { idim / 2 } else { idim };
        let state = MixState::Qsa { kv: QsaKv::new(&self.ctx, self.capacity as usize, kvh, hd, false)?, raw: z(ring * idim)?, bkeys: z(nbmax * bkey_len)? };
        let m = MtpDraft {
            w,
            norm,
            depth,
            state,
            th: z(t * sh)?,
            hin: z(t * sh)?,
            carry: z(sh)?,
            has_carry: false,
            selfh: z(sh)?,
            ep: z(t * h)?,
            ones: DeviceBuffer::from_slice(&self.ctx, &vec![1.0f32; t * st])?,
            zids: DeviceBuffer::zeroed(&self.ctx, t * st)?,
            emb1: DeviceBuffer::zeroed(&self.ctx, h)?,
            pin_emb: PinnedBuffer::zeroed(&self.ctx, h)?,
            pin_pos: PinnedBuffer::zeroed(&self.ctx, t.div_ceil(SPARSE_ROWS))?,
            emb_scratch: Vec::new(),
            h2d_done: Event::new_untimed(&self.ctx)?,
            h2d_pending: false,
        };
        // MTP uses NVFP4 for both routed matrices and feeds full chunks through the
        // trunk scratch, even when P1 has only been temporarily switched off.
        let mut bytes = m.w.bytes as u64 + m.state_bytes();
        if let Some(p) = &mut self.s.p1 {
            let added = QAct::ensure_f16_pair(&self.ctx, &mut p.qa, &mut p.qx)?;
            if added != 0 {
                eprintln!("qwen4 IQ prefill: restored qa.h and qx.h for MTP ({added} additional scratch bytes)");
                bytes += added;
            }
        }
        self.mtp = Some(m);
        Ok(bytes)
    }

    /// Q4-13M: the attached MTP draft's (most drafts per round, hidden norm, weight bytes, state bytes).
    pub fn mtp_info(&self) -> Option<(usize, HNorm, u64, u64)> {
        self.mtp.as_ref().map(|m| (m.depth, m.norm, m.w.bytes as u64, m.state_bytes()))
    }

    /// Q4-13M: switches the MTP draft's hidden norm; only before the first token (after [`Session::reset`]), so that
    /// every row of its state used the same norm.
    pub fn set_mtp_norm(&mut self, norm: HNorm) -> Result<()> {
        if self.pos != 0 || self.txn.committed() != 0 {
            return Err(bad("the MTP hidden norm changes only before the first token".into()));
        }
        self.mtp.as_mut().ok_or_else(|| bad("no MTP draft attached".into()))?.norm = norm;
        Ok(())
    }

    /// Q4-13M: the committed tokens `tokens` (at `pos..`, their final streams in the last launch's first rows) enter
    /// the MTP block as (streams of the position before, embedding): the carry with `tokens[0]`, then each row with
    /// the next token; the last row becomes the carry. The first launch of a request has no carry and drops
    /// `tokens[0]`.
    pub(super) fn feed_mtp(&mut self, pos: u32, tokens: &[u32]) -> Result<()> {
        let Some(m) = self.mtp.as_mut() else { return Ok(()) };
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        #[cfg(debug_assertions)]
        debug_assert!(self.emb_tokens.len() >= n && self.emb_tokens[..n] == *tokens, "feed_mtp requires self.s.emb to hold the committed tokens");
        let sh = (self.w.spec.hidden * self.w.spec.hc.streams) as usize;
        let st = &self.stream;
        let plan = mtp_feed_plan(m.has_carry, pos, n)?;
        if m.has_carry {
            m.hin.copy_range_from_async(0, &m.carry, 0, sh, st)?;
            m.hin.copy_range_from_async(sh, &m.th, 0, (n - 1) * sh, st)?;
        } else {
            m.hin.copy_range_from_async(0, &m.th, 0, (n - 1) * sh, st)?;
        }
        m.carry.copy_range_from_async(0, &m.th, (n - 1) * sh, sh, st)?;
        m.has_carry = true;
        if plan.rows > 0 {
            self.mtp_run(MtpEmb::Device { start_row: plan.emb_start_row, tokens: &tokens[plan.emb_start_row..] }, plan.pos, false)?;
        }
        Ok(())
    }

    /// Q4-13M: one MTP launch of `emb`'s rows at `pos..`: the input streams in `hin`'s first rows, the
    /// tokens' embeddings from either `self.s.emb` (for committed `feed_mtp` tokens) or `MtpDraft::pin_emb`
    /// (for single-token `propose_mtp` drafts). Keeps the last row's output streams in `selfh`; with `head`,
    /// the last row's draft logits go to `s.logits` (row 0). Enqueues asynchronously on `self.stream`.
    fn mtp_run(&mut self, emb: MtpEmb<'_>, pos: u32, head: bool) -> Result<()> {
        let Session { w, stream, ops, s, capacity, mtp, row_maps, .. } = self;
        let m = mtp.as_mut().ok_or_else(|| bad("no MTP draft attached".into()))?;
        let sp = &w.spec;
        let (h, stn) = (sp.hidden, sp.hc.streams);
        let (hu, shw) = (h as usize, (h * stn) as usize);
        let t = match emb {
            MtpEmb::Device { tokens, .. } => tokens.len(),
            MtpEmb::Single(_) => 1,
        };
        if t == 0 || t > s.tmax || pos as usize + t > *capacity as usize {
            return Err(bad(format!("MTP launch of {t} rows at {pos} (tmax {}, capacity {capacity})", s.tmax)));
        }
        match emb {
            MtpEmb::Device { tokens, .. } => {
                if let Some(&tok) = tokens.iter().find(|&&tok| tok >= sp.vocab) {
                    return Err(bad(format!("token {tok} outside the vocabulary")));
                }
            }
            MtpEmb::Single(tok) if tok >= sp.vocab => {
                return Err(bad(format!("token {tok} outside the vocabulary")));
            }
            MtpEmb::Single(_) => {}
        }
        let nt = t as u32;
        let eps = sp.rms_eps as f32;
        if m.h2d_pending {
            m.h2d_done.synchronize()?;
            m.h2d_pending = false;
        }
        let rl = fill_row_positions(pos, t, m.pin_pos.as_mut_slice());
        match emb {
            MtpEmb::Device { start_row, .. } => {
                s.pos.copy_prefix_from_pinned_async(&m.pin_pos, rl, stream)?;
                m.h2d_done.record(stream)?;
                m.h2d_pending = true;
                let view = s.emb.view(start_row * hu, t * hu)?;
                ops.q4.embed_streams(stream, &view, &mut s.inp, h, 1, nt)?;
            }
            MtpEmb::Single(tok) => {
                gather_embed_rows_into(&[tok], sp.vocab, hu, &w.set, &w.emb_loc, row_maps.as_ref(), &mut m.emb_scratch, m.pin_emb.as_mut_slice())?;
                let copy = m.emb1.copy_prefix_from_pinned_async(&m.pin_emb, hu, stream).and_then(|()| s.pos.copy_prefix_from_pinned_async(&m.pin_pos, rl, stream));
                let rec = m.h2d_done.record(stream);
                if rec.is_ok() {
                    m.h2d_pending = true;
                }
                copy?;
                rec?;
                ops.q4.embed_streams(stream, &m.emb1, &mut s.inp, h, 1, 1)?;
            }
        }
        // e: fc_embedding . enorm(embedding), per row.
        ops.q4.rms_groups(stream, &s.inp, hu, &m.w.enorm, &mut s.o, hu, h, 1, eps, nt)?;
        mm(ops, stream, &m.w.fc_e, &s.o, &mut m.ep, t, &s.zero_ids)?;
        // h: hnorm over all streams (or each), fc_hidden per stream, plus e in every stream.
        let (group, groups) = match m.norm {
            HNorm::Global => (h * stn, 1),
            HNorm::PerStream => (h, stn),
        };
        ops.q4.rms_groups(stream, &m.hin, shw, &m.w.hnorm, &mut s.n, shw, group, groups, eps, nt)?;
        mm(ops, stream, &m.w.fc_h, &s.n, &mut s.x, t * stn as usize, &m.zids)?;
        ops.q4.hc_inject(stream, &mut s.x, &m.ep, &m.ones, stn, h, nt)?;
        s.n_ready = false;
        s.route_visit = ROUTE_LOG_VISITS;
        layer_forward(ops, stream, sp, &m.w.layer, &mut m.state, None, s, *capacity, nt, TapDst::None, None, None, None, None, false)?;
        m.selfh.copy_range_from_async(0, &s.x, (t - 1) * shw, shw, stream)?;
        if head {
            let hc = &m.w.head;
            ops.q4.rms_groups(stream, &s.x, shw, &hc.norm, &mut s.n, shw, h, stn, eps, nt)?;
            mm(ops, stream, &hc.dz, &s.n, &mut s.dz, t, &s.zero_ids)?;
            ops.q4.hc_mix(stream, &s.n, &s.dz, hc.dz.n as usize, &hc.up, sp.hc.lowrank, &mut s.inp, None, stn, h, nt)?;
            let last = s.inp.view((t - 1) * hu, hu)?;
            mm(ops, stream, &w.lm_head, &last, &mut s.logits, 1, &s.zero_ids)?;
        }
        Ok(())
    }

    /// Q4-13M: the MTP draft's `depth` tokens after `anchor` (sampled from the last logits, not yet consumed) at the
    /// committed boundary, outside any speculative step: the first step on the trunk's streams of the last committed
    /// position, each later one on the block's own output. With `logits`, each step's draft logits are appended.
    pub fn propose_mtp(&mut self, anchor: u32, depth: usize, mut logits: Option<&mut Vec<f32>>) -> Result<Vec<u32>> {
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("propose inside a speculative step".into()));
        }
        let (most, has_carry) = self.mtp.as_ref().map(|m| (m.depth, m.has_carry)).ok_or_else(|| bad("no MTP draft attached".into()))?;
        if depth == 0 || depth > most {
            return Err(bad(format!("MTP depth {depth}: attached for 1..={most}")));
        }
        if !has_carry || self.pos == 0 {
            return Err(bad("MTP propose before the first committed token".into()));
        }
        let sh = (self.w.spec.hidden * self.w.spec.hc.streams) as usize;
        let v = self.w.spec.vocab as usize;
        let mut drafts = Vec::with_capacity(depth);
        let mut tok = anchor;
        for i in 0..depth {
            {
                let MtpDraft { hin, carry, selfh, .. } = self.mtp.as_mut().expect("checked above");
                hin.copy_range_from_async(0, if i == 0 { carry } else { selfh }, 0, sh, &self.stream)?;
            }
            self.mtp_run(MtpEmb::Single(tok), self.pos - 1 + i as u32, true)?;
            tok = match logits.as_deref_mut() {
                // The checks keep the logits; the host picks from them.
                Some(out) => {
                    self.stream.synchronize()?;
                    let l = self.s.logits.to_vec_range(0, v)?;
                    out.extend_from_slice(&l);
                    first_max(&l)
                }
                None => {
                    if !self.gpu_greedy {
                        self.stream.synchronize()?;
                    }
                    self.greedy_rows(1)?[0]
                }
            };
            self.mtp.as_mut().expect("checked above").h2d_pending = false;
            drafts.push(tok);
        }
        Ok(drafts)
    }

    /// Q4-13M check: the final trunk streams of the last launch's first `rows` rows (host copy).
    pub fn mtp_trunk_rows(&self, rows: usize) -> Result<Vec<f32>> {
        let m = self.mtp.as_ref().ok_or_else(|| bad("no MTP draft attached".into()))?;
        m.th.to_vec_range(0, rows * (self.w.spec.hidden * self.w.spec.hc.streams) as usize)
    }

    /// Q4-13: the draft's `block - 1` tokens after `anchor` (sampled from the last logits, not yet
    /// consumed) at the committed boundary, outside any speculative step. With `detail`, the draft
    /// rows' candidates and selector gates.
    pub fn propose(&mut self, anchor: u32, detail: Option<&mut ProposalDetail>) -> Result<Vec<u32>> {
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("propose inside a speculative step".into()));
        }
        if self.dlazy && detail.is_none() {
            return Ok(self.propose_drawn(anchor, Draw::default())?.ids);
        }
        self.feed(true, &mut [])?;
        let row = self.embed_row(anchor)?;
        let d = self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?;
        d.propose(&self.ops.gemv, &self.stream, &self.w.lm_head, &row, anchor, self.pos, detail)
    }

    /// L1 (v3.0.428, `ASTRAL_Q4_DRAFT_TAIL`, experimental): [`GpuDraft::propose_tail`] at the committed boundary.
    pub fn propose_tail(&mut self, anchor: u32) -> Result<Option<Vec<u32>>> {
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("propose inside a speculative step".into()));
        }
        let d = self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?;
        d.propose_tail(&self.stream, anchor, self.pos)
    }
}
