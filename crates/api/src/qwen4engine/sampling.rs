// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Sampled tokens: candidates, the draw, and whether a draft holds.

use super::*;

/// A round to judge: the anchor and the drafts, from position `c0`, and the distribution each draft was drawn from (none: not drawn).
pub(super) struct Round<'a> {
    pub(super) step: &'a [u32],
    pub(super) dist: &'a [Vec<(u32, f64)>],
    pub(super) c0: u64,
    pub(super) limit: usize,
}

/// Q4-21: a sampled speculative round's verify of `step` (the anchor, then the drafts) from position `c0`: how many drafts are accepted
/// and the token after them.
pub(super) fn judge_rows(s: &mut Session, st: &mut Stats, sp: &Sampling, gpu: bool, r: &Round<'_>, scratch: &mut SampleScratch) -> Result<(usize, u32)> {
    if gpu {
        s.expect_cands(sp.span(), sp.top_k as usize);
    }
    let rows = s.verify_rows(r.step)?;
    let result = (|| {
        let found = if gpu { Some(s.cand_rows(rows, sp.span(), sp.top_k as usize)?) } else { None };
        judge_found(s, st, sp, found.as_deref(), 0, r, scratch)?.ok_or_else(invalid_target)
    })();
    if result.is_err() {
        s.rollback()?;
    }
    result
}

pub(super) fn invalid_target() -> AstralError {
    AstralError::Invalid("sampling: invalid target distribution".into())
}

/// [`judge_rows`] on the last verify's rows from `at` on, whose candidates are `found` (within the request's span or a wider one).
pub(super) fn judge_found(s: &Session, st: &mut Stats, sp: &Sampling, found: Option<&[Cands]>, at: usize, r: &Round<'_>, scratch: &mut SampleScratch) -> Result<Option<(usize, u32)>> {
    judge_targets(st, sp, found, |i| s.logits_row(at + i), r, scratch)
}

pub(super) fn judge_targets(
    st: &mut Stats,
    sp: &Sampling,
    found: Option<&[Cands]>,
    read: impl Fn(usize) -> Result<Vec<f32>>,
    r: &Round<'_>,
    scratch: &mut SampleScratch,
) -> Result<Option<(usize, u32)>> {
    let Round { step, dist, c0, .. } = *r;
    let drafts = step.get(1..).ok_or_else(|| AstralError::Invalid("sampling: missing anchor".into()))?;
    let mut acc = 0;
    for i in 0..step.len() {
        if i == r.limit {
            // emit_round stops at the accepted terminal draft before examining next.
            return Ok(Some((acc, drafts[i - 1])));
        }
        let Some(mass) = sp.row_mass(found.map(|f| &f[i]), || read(i), st, scratch)? else { return Ok(None) };
        let pos = c0 + i as u64 + 1;
        match drafts.get(i) {
            Some(&d) => match dist
                .get(i)
                .map_or_else(|| judge(&scratch.weights, mass, d, sp.seed, pos), |q| judge_drawn_into(&scratch.weights, mass, d, q, sp.seed, pos, &mut scratch.draft_probs, &mut scratch.rest))
            {
                None => acc += 1,
                Some(x) => return Ok(Some((acc, x))),
            },
            None => return Ok(Some((acc, pick(&scratch.weights, unit(sp.seed, pos) * mass)))),
        }
    }
    Err(AstralError::Invalid("sampling: missing target row".into()))
}

/// A uniform draw in [0, 1) from the seed and the position (SplitMix64).
pub(super) fn unit(seed: u64, pos: u64) -> f64 {
    let mut z = (seed ^ pos.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// Draws one token at `s.committed()` from row 0 of the last launch's logits (candidates on the GPU when `gpu` is active).
pub(super) fn draw_row0(s: &mut Session, st: &mut Stats, sp: &Sampling, gpu: bool, scratch: &mut SampleScratch) -> Result<u32> {
    let found = if gpu { Some(s.cand_rows(1, sp.span(), sp.top_k as usize)?) } else { None };
    let mass = sp.row_mass(found.as_ref().map(|rows| &rows[0]), || s.logits_row(0), st, scratch)?.ok_or_else(invalid_target)?;
    Ok(pick(&scratch.weights, unit(sp.seed, s.committed()) * mass))
}

/// Q4-21: one plain step of a sampled request: consumes `t` and draws the next token (candidates on the GPU with `gpu`).
pub(super) fn sampled_step(s: &mut Session, st: &mut Stats, sp: &Sampling, gpu: bool, t: u32, scratch: &mut SampleScratch) -> Result<u32> {
    s.step_launch(t)?;
    draw_row0(s, st, sp, gpu, scratch)
}

/// Q4-21: a draw never takes a token whose weight exp((logit - max) / temperature) is below exp(-SAMPLE_NATS), about 2e-9
/// of the most likely token's: the candidates are then a few hundred, found on the GPU (ASTRAL_Q4_GPU_SAMPLE) or the host alike.
const SAMPLE_NATS: f32 = 20.0;

/// Q4-21 (ASTRAL_Q4_SPEC_SAMPLE): the acceptance draw of a position uses another stream than its token draw.
pub(super) const ACCEPT_SALT: u64 = 0x5DEE_CE66_D1A4_F00D;
/// The draws of the drafts, apart from both others at the same position.
const DRAFT_SALT: u64 = 0x2B99_2DDF_A232_49D6;

/// A request's sampling: temperature, top_p, top_k (0: off; audit F4) and seed.
pub(super) struct Sampling {
    pub(super) temp: f32,
    pub(super) top_p: f32,
    pub(super) top_k: u32,
    pub(super) seed: u64,
}

impl Sampling {
    /// The candidates' logit span: weight >= exp(-SAMPLE_NATS) at this temperature.
    pub(super) fn span(&self) -> f32 {
        SAMPLE_NATS * self.temp
    }

    /// How the drafts after position `c0` are drawn at `r` times the request's temperature.
    pub(super) fn draw(&self, r: f32, c0: u64) -> Draw {
        let mut d = Draw { it: 1.0 / (r * self.temp), ..Draw::default() };
        for (u, pos) in d.u.iter_mut().zip(c0 + 1..) {
            *u = unit(self.seed ^ DRAFT_SALT, pos) as f32;
        }
        d
    }

    /// Only validate rows reached by the draw. Later speculative rows can be discarded after rejection.
    pub(super) fn row_mass(&self, found: Option<&Cands>, read: impl FnOnce() -> Result<Vec<f32>>, st: &mut Stats, scratch: &mut SampleScratch) -> Result<Option<f64>> {
        let max = match found {
            Some((max, Some(c))) => {
                let lo = *max - self.span();
                scratch.cands.clear();
                scratch.cands.extend(c.iter().copied().filter(|p| p.1 >= lo));
                *max
            }
            fallback => {
                if fallback.is_some() {
                    st.sample_full_rows += 1;
                }
                host_cands_into(&read()?, self.span(), self.top_k as usize, &mut scratch.cands)
            }
        };
        Ok(self.dist_into(max, &mut scratch.cands, &mut scratch.weights))
    }

    /// The distribution a row's candidates `(max, [(id, logit)])` give: by logit (ties by id), the first top_k, then the smallest
    /// prefix whose weight reaches top_p of theirs; writes `(id, weight)` into `w` and returns the weights' sum.
    pub(super) fn dist_into(&self, max: f32, c: &mut Vec<(u32, f32)>, w: &mut Vec<(u32, f64)>) -> Option<f64> {
        w.clear();
        if !max.is_finite() || c.is_empty() {
            return None;
        }
        let by = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let k = self.top_k as usize;
        if k > 0 && k < c.len() {
            // The order is total, so the first k are the same as a full sort's.
            c.select_nth_unstable_by(k, by);
            c.truncate(k);
        }
        c.sort_unstable_by(by);
        let inv = 1.0 / f64::from(self.temp);
        w.extend(c.iter().map(|&(i, x)| (i, ((f64::from(x) - f64::from(max)) * inv).exp())));
        let total: f64 = w.iter().map(|p| p.1).sum();
        if !total.is_finite() || total <= 0.0 {
            w.clear();
            return None;
        }
        if self.top_p < 1.0 {
            let goal = f64::from(self.top_p) * total;
            let mut acc = 0.0;
            if let Some(k) = w.iter().position(|p| {
                acc += p.1;
                acc >= goal
            }) {
                w.truncate(k + 1);
            }
        }
        Some(w.iter().map(|p| p.1).sum())
    }

    /// Convenience wrapper over [`Sampling::dist_into`] returning an owned weights vector.
    #[cfg(test)]
    pub(super) fn dist(&self, (max, mut c): (f32, Vec<(u32, f32)>)) -> (Vec<(u32, f64)>, f64) {
        let mut w = Vec::with_capacity(c.len());
        let mass = self.dist_into(max, &mut c, &mut w).expect("valid test row");
        (w, mass)
    }
}

/// A row's candidates from the device: its largest finite logit, and the (index, logit) pairs (None: too many).
pub(super) type Cands = (f32, Option<Vec<(u32, f32)>>);

/// Whether candidate `a` ranks ahead of `b` in the sampling order (`logit desc, id asc`).
#[inline]
fn cand_better(a: (u32, f32), b: (u32, f32)) -> bool {
    a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)).is_gt()
}

/// Restores the min-heap invariant (worst candidate at `heap[0]`) from `pos` downward.
#[inline]
fn sift_down(heap: &mut [(u32, f32)], mut pos: usize) {
    let n = heap.len();
    loop {
        let left = 2 * pos + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let worst = if right < n && cand_better(heap[left], heap[right]) { right } else { left };
        if !cand_better(heap[pos], heap[worst]) {
            break;
        }
        heap.swap(pos, worst);
        pos = worst;
    }
}

/// A row's candidates read on the host into `out`: its largest finite logit and every finite `(index, logit)` within `span` of it
/// (the bound computed in f32 as in `astral_q4_sample_cand`). When `0 < top_k <= SAMPLE_CAP`, maintains a bounded top-`k` set in a
/// single pass so the host fallback avoids scanning twice or growing `out` past `top_k`.
pub(super) fn host_cands_into(l: &[f32], span: f32, top_k: usize, out: &mut Vec<(u32, f32)>) -> f32 {
    out.clear();
    if top_k > 0 && top_k <= SAMPLE_CAP {
        if out.capacity() < top_k {
            out.reserve(top_k);
        }
        let mut iter = l.iter().enumerate();
        for (i, &x) in iter.by_ref() {
            if x.is_finite() {
                out.push((i as u32, x));
                if out.len() == top_k {
                    break;
                }
            }
        }
        if out.is_empty() {
            return f32::NEG_INFINITY;
        }
        if out.len() == top_k {
            for p in (0..top_k / 2).rev() {
                sift_down(out, p);
            }
            let mut min_val = out[0].1;
            for (i, &x) in iter {
                if x >= min_val && x.is_finite() {
                    let cand = (i as u32, x);
                    if cand_better(cand, out[0]) {
                        out[0] = cand;
                        sift_down(out, 0);
                        min_val = out[0].1;
                    }
                }
            }
        }
        let m = out.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
        let lo = m - span;
        out.retain(|p| p.1 >= lo);
        return m;
    }
    let m = l.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        return m;
    }
    let lo = m - span;
    out.extend(l.iter().enumerate().filter(|(_, x)| x.is_finite() && **x >= lo).map(|(i, &x)| (i as u32, x)));
    m
}

/// A row's candidates read on the host: its largest finite logit and every finite (index, logit) within `span` of it, the same
/// set as `astral_q4_sample_cand` (the bound computed in f32 as there).
#[cfg(test)]
pub(super) fn host_cands(l: &[f32], span: f32) -> (f32, Vec<(u32, f32)>) {
    let mut c = Vec::new();
    let m = host_cands_into(l, span, 0, &mut c);
    (m, c)
}

/// The first token at which the running weight passes `target` (the last one if none does; 0 for none).
pub(super) fn pick(w: &[(u32, f64)], target: f64) -> u32 {
    let mut c = 0.0;
    for &(i, p) in w {
        c += p;
        if target < c {
            return i;
        }
    }
    w.last().map_or(0, |p| p.0)
}

/// Q4-21 (ASTRAL_Q4_SPEC_SAMPLE): the draft's token `d` at `pos` (the draft is greedy: it proposes `d` with probability 1) is
/// accepted with the target's probability of `d` (None); otherwise the token drawn from the target's other tokens. The token at
/// `pos` then follows the target's distribution `w` (speculative sampling with a one-point draft distribution).
pub(super) fn judge(w: &[(u32, f64)], mass: f64, d: u32, seed: u64, pos: u64) -> Option<u32> {
    judge_at(w, mass, d, unit(seed ^ ACCEPT_SALT, pos), unit(seed, pos))
}

/// [`judge`] with its two uniforms: `take` for the draft, `draw` for the token in its place.
pub(super) fn judge_at(w: &[(u32, f64)], mass: f64, d: u32, take: f64, draw: f64) -> Option<u32> {
    let pd = w.iter().find(|p| p.0 == d).map_or(0.0, |p| p.1);
    if take * mass < pd {
        return None;
    }
    let mut rm = 0.0;
    let mut last = None;
    for &(i, p) in w {
        if i != d {
            rm += p;
            last = Some(i);
        }
    }
    let Some(last) = last else {
        return Some(d);
    };
    let target = draw * rm;
    let mut c = 0.0;
    for &(i, p) in w {
        if i != d {
            c += p;
            if target < c {
                return Some(i);
            }
        }
    }
    Some(last)
}

/// [`judge`] for a draft drawn from `q` (probabilities): accepted with probability min(1, p / q) for the target's p, else replaced by a
/// draw from what p has over q. The token at `pos` follows the target's distribution whatever q is.
#[allow(clippy::too_many_arguments)]
pub(super) fn judge_drawn_into(w: &[(u32, f64)], mass: f64, d: u32, q: &[(u32, f64)], seed: u64, pos: u64, draft_probs: &mut DraftProbs, rest: &mut Vec<(u32, f64)>) -> Option<u32> {
    judge_drawn_at_into(w, mass, d, q, unit(seed ^ ACCEPT_SALT, pos), unit(seed, pos), draft_probs, rest)
}

/// [`judge_drawn_into`] with its two uniforms, as [`judge_at`].
#[allow(clippy::too_many_arguments)]
pub(super) fn judge_drawn_at_into(w: &[(u32, f64)], mass: f64, d: u32, q: &[(u32, f64)], take: f64, draw: f64, draft_probs: &mut DraftProbs, rest: &mut Vec<(u32, f64)>) -> Option<u32> {
    let of = |v: &[(u32, f64)], t: u32| v.iter().find(|p| p.0 == t).map_or(0.0, |p| p.1);
    if take * of(q, d) < of(w, d) / mass {
        return None;
    }
    draft_probs.clear();
    rest.clear();
    for &(id, prob) in q {
        draft_probs.entry(id).or_insert(prob);
    }
    let mut rm = 0.0;
    for &(i, p) in w {
        let r = p / mass - draft_probs.get(&i).copied().unwrap_or(0.0);
        if r > 0.0 {
            rest.push((i, r));
            rm += r;
        }
    }
    Some(if rest.is_empty() { pick(w, draw * mass) } else { pick(rest, draw * rm) })
}

/// Convenience wrapper over [`judge_drawn_into`] for tests.
#[cfg(test)]
pub(super) fn judge_drawn(w: &[(u32, f64)], mass: f64, d: u32, q: &[(u32, f64)], seed: u64, pos: u64) -> Option<u32> {
    let (mut draft_probs, mut rest) = (DraftProbs::default(), Vec::new());
    judge_drawn_into(w, mass, d, q, seed, pos, &mut draft_probs, &mut rest)
}

/// Convenience wrapper over [`judge_drawn_at_into`] for tests.
#[cfg(test)]
pub(super) fn judge_drawn_at(w: &[(u32, f64)], mass: f64, d: u32, q: &[(u32, f64)], take: f64, draw: f64) -> Option<u32> {
    let (mut draft_probs, mut rest) = (DraftProbs::default(), Vec::new());
    judge_drawn_at_into(w, mass, d, q, take, draw, &mut draft_probs, &mut rest)
}

/// A terminal accepted draft has no observable successor. Mirror emit's budget transitions without sending tokens.
pub(super) fn target_limit(job: &Job, st: &Stats, drafts: &[u32]) -> usize {
    let mut left = st.think_left;
    for (i, &token) in drafts.iter().enumerate() {
        if job.stop_ids.contains(&token) || st.emitted + i + 1 >= job.max_tokens || job.halt.load(Ordering::Relaxed) || job.cancel.load(Ordering::Relaxed) {
            return i + 1;
        }
        if let (Some(n), Some(b)) = (left, &job.think) {
            if crate::qwen4chat::ends_reasoning(token, b.close, b.tool_open) {
                left = None;
            } else if n <= 1 {
                return i + 1;
            } else {
                left = Some(n - 1);
            }
        }
    }
    drafts.len() + 1
}
