// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Candidate tokens of sampled rows, found on the device.

use super::*;

/// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): the most candidates [`Session::cand_rows`] returns for one row.
pub const SAMPLE_CAP: usize = 4096;
/// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): the most `astral_q4_sample_cand` launches [`Session::cand_rows`] makes.
pub const SAMPLE_TRIES: usize = 10;
/// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): candidate buffer, per-row spans, and reusable pinned staging buffers for [`Session::cand_rows`].
pub(super) struct Cand {
    pub(super) buf: DeviceBuffer<u32>,
    spans: DeviceBuffer<f32>,
    spans_pin: PinnedBuffer<f32>,
    head_pin: PinnedBuffer<u32>,
    body_pin: PinnedBuffer<u32>,
}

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
pub(super) type RowCands = (f32, Option<Vec<(u32, f32)>>);

impl Session {
    /// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): the sampling candidates of the last launch's first `rows` logits rows, found on the device
    /// (`astral_q4_sample_cand`): per row its largest finite logit and every finite (index, logit) within `span` of it, in no
    /// fixed order. A row with more than [`SAMPLE_CAP`] of them: with `top_k` > 0 its span is narrowed (bisection, at most
    /// [`SAMPLE_TRIES`] launches) until it holds between top_k and SAMPLE_CAP, which contain its top_k exactly (every logit at or
    /// above the k-th largest); otherwise, or when no span fits, None (read the row with [`Session::logits_row`]).
    /// An empty candidate list denotes an invalid target, distinct from a full readback.
    /// The caller checks it only if sampling reaches that row in a speculative or mixed batch.
    pub fn cand_rows(&mut self, rows: usize, span: f32, top_k: usize) -> Result<Vec<(f32, Option<Vec<(u32, f32)>>)>> {
        if self.s.sample_sel {
            return self.cand_rows_sel(rows, span, top_k);
        }
        let v = self.w.spec.vocab as usize;
        let lmax = self.s.lmax.max(rows);
        if self.s.cand.as_ref().is_none_or(|b| b.spans.len() < rows) {
            self.s.cand = Some(Cand {
                buf: DeviceBuffer::zeroed(&self.ctx, 2 * lmax * (1 + SAMPLE_CAP))?,
                spans: DeviceBuffer::zeroed(&self.ctx, lmax)?,
                spans_pin: PinnedBuffer::zeroed(&self.ctx, lmax)?,
                head_pin: PinnedBuffer::zeroed(&self.ctx, 2 * lmax)?,
                body_pin: PinnedBuffer::zeroed(&self.ctx, 2 * lmax * SAMPLE_CAP)?,
            });
        }
        let c = self.s.cand.as_mut().ok_or_else(|| bad("cand_rows: no buffer".into()))?;
        let mut out: Vec<Option<(f32, Option<Vec<(u32, f32)>>)>> = vec![None; rows];
        let (mut lo, mut hi, mut cur) = (vec![0.0f32; rows], vec![span; rows], vec![span; rows]);
        let mut ready = Vec::with_capacity(rows);
        for t in 0..SAMPLE_TRIES {
            let sp = c.spans_pin.as_mut_slice();
            sp[..rows].fill(-1.0f32);
            for r in (0..rows).filter(|&r| out[r].is_none()) {
                sp[r] = cur[r];
            }
            c.spans.copy_prefix_from_pinned_async(&c.spans_pin, rows, &self.stream)?;
            self.ops.q4.sample_cand(&self.stream, &self.s.logits, v as u32, v, &c.spans, SAMPLE_CAP as u32, &mut c.buf, rows as u32)?;
            c.buf.copy_range_to_pinned_async(0, 2 * rows, &mut c.head_pin, 0, &self.stream)?;
            self.stream.synchronize()?;
            let head = c.head_pin.as_slice();
            ready.clear();
            let mut need_body = false;
            for r in 0..rows {
                if out[r].is_some() {
                    continue;
                }
                let (max, n) = (f32::from_bits(head[2 * r]), head[2 * r + 1] as usize);
                if n <= SAMPLE_CAP && (t == 0 || n >= top_k) {
                    if n == 0 {
                        out[r] = Some((max, Some(Vec::new())));
                    } else {
                        c.buf.copy_range_to_pinned_async(2 * rows + 2 * SAMPLE_CAP * r, 2 * n, &mut c.body_pin, 2 * SAMPLE_CAP * r, &self.stream)?;
                        ready.push((r, max, n));
                        need_body = true;
                    }
                } else if top_k == 0 || t + 1 == SAMPLE_TRIES {
                    out[r] = Some((max, None));
                } else {
                    if n > SAMPLE_CAP {
                        hi[r] = cur[r];
                    } else {
                        lo[r] = cur[r];
                    }
                    cur[r] = if lo[r] == 0.0 { hi[r] / 4.0 } else { 0.5 * (lo[r] + hi[r]) };
                }
            }
            if need_body {
                self.stream.synchronize()?;
                let body = c.body_pin.as_slice();
                for &(r, max, n) in &ready {
                    let off = 2 * SAMPLE_CAP * r;
                    out[r] = Some((max, Some(body[off..off + 2 * n].as_chunks::<2>().0.iter().map(|p| (p[0], f32::from_bits(p[1]))).collect())));
                }
            }
            if out.iter().all(Option::is_some) {
                break;
            }
        }
        out.into_iter().map(|o| o.ok_or_else(|| bad("cand_rows: a row left open".into()))).collect()
    }

    /// S4-a (`ASTRAL_Q4_SAMPLE_SEL`, default on; `=0` disables): [`Session::cand_rows`] in one launch sequence, one synchronize and two copies. A row
    /// over SAMPLE_CAP keeps, with top_k > 0, every logit at or above its top_k-th largest (the bisection's sets hold them too,
    /// so the ordered top_k is the same); the rows that still do not fit come back None.
    fn cand_rows_sel(&mut self, rows: usize, span: f32, top_k: usize) -> Result<Vec<RowCands>> {
        let ahead = self.s.cand_sel.as_mut().and_then(|b| b.ahead.take());
        if ahead != Some((rows, span.to_bits(), top_k)) {
            self.cand_launch(rows, span, top_k)?;
            self.stream.synchronize()?;
        }
        let b = self.s.cand_sel.as_mut().ok_or_else(|| bad("cand_rows_sel: no buffer".into()))?;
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
            let bp = b.body_pin.as_mut().ok_or_else(|| bad("cand_rows_sel: no body_pin".into()))?;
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
                let pairs = body.get(2 * o..2 * (o + n)).ok_or_else(|| bad(format!("cand_rows_sel: {n} candidates at {o} of {total}")))?;
                Ok((max, Some(pairs.as_chunks::<2>().0.iter().map(|p| (p[0], f32::from_bits(p[1]))).collect())))
            })
            .collect()
    }

    /// The kernels of [`Session::cand_rows_sel`] on the last launch's rows and the copy of their first results, on the stream.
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
    /// with `ASTRAL_Q4_CAND_AHEAD=1` a lazy verify selects them behind its own kernels. A hint: the candidates are the same without it.
    pub fn expect_cands(&mut self, span: f32, top_k: usize) {
        self.s.cand_ask = (self.s.cand_ahead && self.s.sample_sel).then_some((span, top_k));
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
