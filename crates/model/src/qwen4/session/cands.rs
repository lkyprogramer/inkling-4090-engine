// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Candidate tokens of sampled rows, found on the device.

use super::*;

/// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): the most candidates [`Session::cand_rows`] returns for one row.
pub const SAMPLE_CAP: usize = 4096;

/// S4-a: the selection's scratch and output for up to `rows` rows, the head of the output on the host (its first `3 rows` words and
/// [`CAND_PAIRS`] pairs, copied behind the kernels), and what the last selection launched ahead was for (rows, span bits, top_k).
pub(super) struct CandSel {
    sel: DeviceBuffer<u32>,
    pub(super) out: DeviceBuffer<u32>,
    pub(super) host: PinnedBuffer<u8>,
    body_pin: Option<PinnedBuffer<u32>>,
    pub(super) rows: usize,
    pub(super) ahead: Option<(usize, u32, usize)>,
}
/// Candidates copied with the heads: more are read in a second copy.
const CAND_PAIRS: usize = 2048;

/// S4-a: a row's largest finite logit and its candidates (None: read the row whole), as [`Session::cand_rows`] returns them.
pub type RowCands = (f32, Option<Vec<(u32, f32)>>);

impl Session {
    /// The sampling candidates of the last launch's first `rows` logits rows, found on the device (`Qwen4Ops::sample_sel`): per row its
    /// largest finite logit and every finite (index, logit) within `span` of it, in no fixed order. A row with more than [`SAMPLE_CAP`] of them
    /// keeps, with `top_k` > 0, every logit at or above its top_k-th largest; a row that still does not fit is None (read it with
    /// [`Session::logits_row`]). An empty candidate list denotes an invalid target, distinct from a full readback: the caller checks it only
    /// if sampling reaches that row in a speculative or mixed batch.
    pub fn cand_rows(&mut self, rows: usize, span: f32, top_k: usize) -> Result<Vec<RowCands>> {
        let ahead = self.s.cand_sel.as_mut().and_then(|b| b.ahead.take());
        if ahead != Some((rows, span.to_bits(), top_k)) {
            self.cand_launch(rows, span, top_k)?;
            self.stream.synchronize()?;
        }
        let b = self.s.cand_sel.as_mut().ok_or_else(|| bad("cand_rows: no buffer".into()))?;
        let words = |host: &[u8], from: usize, n: usize| host[4 * from..4 * (from + n)].as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect::<Vec<_>>();
        let head = words(b.host.as_slice(), 0, 3 * rows);
        let heads = head.as_chunks::<3>().0;
        let total: usize = heads.iter().filter(|h| h[1] != u32::MAX).map(|h| h[1] as usize).sum();
        let body = if total <= CAND_PAIRS {
            words(b.host.as_slice(), 3 * rows, 2 * total)
        } else {
            let need = 2 * total;
            if b.body_pin.as_ref().is_none_or(|p| p.len() < need) {
                b.body_pin = Some(PinnedBuffer::zeroed(&self.ctx, (2 * b.rows * SAMPLE_CAP).max(need))?);
            }
            let bp = b.body_pin.as_mut().ok_or_else(|| bad("cand_rows: no body_pin".into()))?;
            b.out.copy_range_to_pinned_async(3 * rows, need, bp, 0, &self.stream)?;
            self.stream.synchronize()?;
            bp.as_slice()[..need].to_vec()
        };
        heads
            .iter()
            .map(|h| {
                let max = f32::from_bits(h[0]);
                if h[1] == u32::MAX {
                    return Ok((max, None));
                }
                let (o, n) = (h[2] as usize, h[1] as usize);
                let pairs = body.get(2 * o..2 * (o + n)).ok_or_else(|| bad(format!("cand_rows: {n} candidates at {o} of {total}")))?;
                Ok((max, Some(pairs.as_chunks::<2>().0.iter().map(|p| (p[0], f32::from_bits(p[1]))).collect())))
            })
            .collect()
    }

    /// The kernels of [`Session::cand_rows`] on the last launch's rows and the copy of their first results, on the stream.
    fn cand_launch(&mut self, rows: usize, span: f32, top_k: usize) -> Result<()> {
        let v = self.w.spec.vocab as usize;
        if self.s.cand_sel.as_ref().is_none_or(|b| b.rows < rows) {
            let n = self.s.lmax.max(rows);
            self.s.cand_sel = Some(CandSel {
                sel: DeviceBuffer::zeroed(&self.ctx, astral_kernels::qwen4::sample_sel_scratch(n))?,
                out: DeviceBuffer::zeroed(&self.ctx, n * (3 + 2 * SAMPLE_CAP))?,
                host: PinnedBuffer::zeroed(&self.ctx, 4 * (3 * n + 2 * CAND_PAIRS))?,
                body_pin: None,
                rows: n,
                ahead: None,
            });
        }
        let CandSel { sel, out, host, .. } = self.s.cand_sel.as_mut().ok_or_else(|| bad("cand_launch: no buffer".into()))?;
        let k = u32::try_from(top_k).unwrap_or(u32::MAX);
        self.ops.q4.sample_sel(&self.stream, &self.s.logits, v as u32, v, span, SAMPLE_CAP as u32, k, &mut *sel, &mut *out, rows as u32)?;
        out.copy_range_to_host_async(0, 3 * rows + 2 * CAND_PAIRS.min(rows * SAMPLE_CAP), host, 0, &self.stream)
    }

    /// The next verify's rows will be asked for their candidates within `span` ([`Session::cand_rows`] with the same span and top_k):
    /// a lazy verify selects them behind its own kernels. A hint: the candidates are the same without it.
    pub fn expect_cands(&mut self, span: f32, top_k: usize) {
        self.s.cand_ask = Some((span, top_k));
    }

    /// Launches what [`Session::expect_cands`] asked for behind a verify of `rows` rows.
    pub(super) fn cands_ahead(&mut self, rows: usize) -> Result<()> {
        if let Some((span, k)) = self.s.cand_ask.take() {
            self.cand_launch(rows, span, k)?;
            if let Some(b) = self.s.cand_sel.as_mut() {
                b.ahead = Some((rows, span.to_bits(), k));
            }
        }
        Ok(())
    }

    /// A selection launched ahead is of the launch before: not for the next one's rows.
    pub(super) fn drop_cands(&mut self) {
        if let Some(b) = self.s.cand_sel.as_mut() {
            b.ahead = None;
        }
    }
}
