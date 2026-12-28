// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! A prompt in launches that can stop between two of them.

use super::*;

/// KV-2: a prefill as its launches ([`Session::prefill_start`]).
pub struct PrefillRun {
    pub(super) tokens: Vec<u32>,
    pub(super) marks: Vec<usize>,
    /// Where each launch ends; the next one; the next mark.
    pub(super) ends: Vec<usize>,
    pub(super) at: usize,
    pub(super) next: usize,
    /// The boundary it began at.
    pub(super) start: usize,
    pub(super) need: Option<usize>,
    pub(super) last: bool,
    nl0: bool,
    last_state: bool,
}

impl PrefillRun {
    /// Plans a prefill of `tokens` with `marks` in launches of `tmax` starting at position `start`.
    pub fn plan(tokens: &[u32], marks: &[usize], tmax: usize, start: usize) -> Result<Self> {
        if tokens.is_empty() {
            return Err(bad("empty prompt".into()));
        }
        if tmax == 0 {
            return Err(bad("zero tmax".into()));
        }
        let n = marks.len();
        if marks.windows(2).any(|w| w[0] >= w[1]) || marks.iter().enumerate().any(|(i, &m)| m == 0 || m >= tokens.len() || (m % tmax != 0 && i + 1 < n)) {
            return Err(bad(format!("marks {marks:?} for a prefill of {} tokens in launches of {tmax}", tokens.len())));
        }
        let split = marks.last().copied().filter(|m| m % tmax != 0).unwrap_or(tokens.len());
        let ends = tokens[..split].chunks(tmax).chain(tokens[split..].chunks(tmax)).scan(0, |at, c| {
            *at += c.len();
            Some(*at)
        });
        Ok(PrefillRun { ends: ends.collect(), tokens: tokens.to_vec(), marks: marks.to_vec(), at: 0, next: 0, start, need: None, last: false, nl0: false, last_state: false })
    }

    pub fn is_done(&self) -> bool {
        self.at == self.ends.len()
    }

    /// Logit rows and whether the last QSA may stop after storing its state. Mark callbacks
    /// retain the original launch, including when a mark splits the last chunk in two.
    fn launch_output(&self, to: usize) -> (usize, bool) {
        if self.nl0 && self.at + 1 < self.ends.len() {
            (0, self.last_state && self.marks.get(self.next) != Some(&to))
        } else {
            (1, false)
        }
    }

    /// Tokens of this run already prefilled.
    pub fn done(&self) -> usize {
        if self.at == 0 {
            0
        } else {
            self.ends[self.at - 1]
        }
    }

    /// Advances the run cursor by one launch and returns `Some(o)` when it ended at mark `o`.
    pub fn advance(&mut self) -> Result<Option<usize>> {
        let Some(&to) = self.ends.get(self.at) else { return Err(bad("a launch past the prefill's end".into())) };
        self.at += 1;
        if self.marks.get(self.next) == Some(&to) {
            self.next += 1;
            return Ok(Some(to));
        }
        Ok(None)
    }
}

impl Session {
    /// The prompt in launches of `tmax`; returns the logits after its last token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_chunks(tokens, &[], |_| false, |_, _| Ok(()))?;
        self.s.logits.to_vec_range(0, self.w.spec.vocab as usize)
    }

    /// Q4-15: [`Session::prefill`] asking `stop` before each launch; None when it stopped part-way (the
    /// session then holds part of the prompt: reset() it).
    pub fn prefill_until(&mut self, tokens: &[u32], stop: impl Fn() -> bool) -> Result<Option<Vec<f32>>> {
        self.prefill_until_marked(tokens, &[], |_| stop(), |_, _| Ok(()))
    }

    /// Q4-15: [`Session::prefill_greedy`] asking `stop` before each launch, as [`Session::prefill_until`].
    pub fn prefill_greedy_until(&mut self, tokens: &[u32], stop: impl Fn() -> bool) -> Result<Option<u32>> {
        self.prefill_greedy_until_marked(tokens, &[], |_| stop(), |_, _| Ok(()))
    }

    /// Q4-21: [`Session::prefill_until`] calling `on_mark(self, o)` once the first `o` tokens are in, for each `o` of
    /// `marks` (ascending, inside the prompt, multiples of tmax), between launches: one pass, so the next launch's rows are
    /// still built ahead (PF_OVERLAP) and nothing waits for the logits of a mark. `stop(done)` receives the exact number of
    /// tokens already prefilled before each launch.
    pub fn prefill_until_marked(&mut self, tokens: &[u32], marks: &[usize], stop: impl Fn(usize) -> bool, on_mark: impl FnMut(&mut Self, usize) -> Result<()>) -> Result<Option<Vec<f32>>> {
        if !self.prefill_chunks(tokens, marks, stop, on_mark)? {
            return Ok(None);
        }
        Ok(Some(self.s.logits.to_vec_range(0, self.w.spec.vocab as usize)?))
    }

    /// Q4-21: [`Session::prefill_greedy_until`] with marks, as [`Session::prefill_until_marked`].
    pub fn prefill_greedy_until_marked(&mut self, tokens: &[u32], marks: &[usize], stop: impl Fn(usize) -> bool, on_mark: impl FnMut(&mut Self, usize) -> Result<()>) -> Result<Option<u32>> {
        if !self.prefill_chunks(tokens, marks, stop, on_mark)? {
            return Ok(None);
        }
        Ok(Some(self.greedy_rows(1)?[0]))
    }

    /// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): [`Session::prefill_until_marked`] leaving the logits on the device ([`Session::cand_rows`] or
    /// [`Session::logits_row`] read them). False when `stop(done)` halted the prefill.
    pub fn prefill_launch_until(&mut self, tokens: &[u32], stop: impl Fn(usize) -> bool) -> Result<bool> {
        self.prefill_chunks(tokens, &[], stop, |_, _| Ok(()))
    }

    /// The prompt in launches of `tmax`; false when `stop(done)` said so before one (with `done` tokens already prefilled).
    /// `on_mark` runs after the launch that ends at each offset of `marks`. Marks are multiples of `tmax` except perhaps the last
    /// (Q4-21 ASTRAL_Q4_REUSE_END_IN): the launches then restart there, the tokens after it in launches of `tmax` of their own.
    pub(super) fn prefill_chunks(&mut self, tokens: &[u32], marks: &[usize], stop: impl Fn(usize) -> bool, mut on_mark: impl FnMut(&mut Self, usize) -> Result<()>) -> Result<bool> {
        let mut run = self.prefill_start(tokens, marks)?;
        while !run.is_done() {
            if stop(run.done()) {
                self.staged = None;
                return Ok(false);
            }
            if let Some(o) = self.prefill_next(&mut run)? {
                let r = on_mark(self, o);
                if r.is_err() {
                    self.staged = None;
                }
                r?;
            }
        }
        Ok(true)
    }

    /// KV-2: the launches of [`Session::prefill_until_marked`] for `tokens` and `marks`, to be made one at a time
    /// ([`Session::prefill_next`]).
    pub fn prefill_start(&self, tokens: &[u32], marks: &[usize]) -> Result<PrefillRun> {
        let mut run = PrefillRun::plan(tokens, marks, self.s.tmax, self.pos as usize)?;
        // Q4-21 (DFEED_TAIL): the draft is fed only the rows a proposal at the next stop (a mark or the end) reads, the last
        // window + block before it: a launch before them is not fed, the launch holding their start from there on.
        run.need = self.draft.as_ref().filter(|_| self.dfeed_tail).map(|d| d.ctx_rows());
        // Q4-21 (`ASTRAL_Q4_DFEED_LAST=1`, with DFEED_TAIL): the draft is fed only before the last mark and the end, not before
        // the earlier marks: a request resuming from one of those finds a stale draft window, which costs acceptance (never
        // output) until its own prefill refills it.
        run.last = astral_core::settings::var_os("ASTRAL_Q4_DFEED_LAST").is_some_and(|v| v == "1");
        // Q4-21 (`ASTRAL_Q4_PF_NL0=1`, default off): only the last launch runs the final mixer and the LM head (nothing reads
        // an earlier launch's logits).
        run.nl0 = astral_core::settings::var_os("ASTRAL_Q4_PF_NL0").is_some_and(|v| v == "1");
        run.last_state = run.nl0 && astral_core::settings::var_os("ASTRAL_Q4_PF_LAST_STATE").is_some_and(|v| v == "1");
        Ok(run)
    }

    /// KV-2: the next launch of `run` on the state it was started on; Some(o) when it ended at the mark `o`. After the last one the
    /// logits of the prompt's last token are there ([`Session::greedy_last`], [`Session::logits_row`]).
    pub fn prefill_next(&mut self, run: &mut PrefillRun) -> Result<Option<usize>> {
        let Some(&to) = run.ends.get(run.at) else { return Err(bad("a launch past the prefill's end".into())) };
        let from = run.done();
        if self.pos as usize != run.start + from {
            return Err(bad(format!("prefill launch at {} on a state at {}", run.start + from, self.pos)));
        }
        let stop_at = if run.last && run.next < run.marks.len() { run.marks.len() - 1 } else { run.next };
        let upto = run.start + run.marks.get(stop_at).copied().unwrap_or(run.tokens.len());
        self.prefetch = run.ends.get(run.at + 1).filter(|_| self.pf_overlap).map(|&e| run.tokens[to..e].to_vec());
        let first = run.need.map_or(0, |n| upto.saturating_sub(n).saturating_sub(self.pos as usize));
        self.dfeed_skip = first >= to - from;
        self.dfeed_first = first.min(to - from);
        let (nl, last_state) = run.launch_output(to);
        self.pf_last_state = last_state && !self.lacks() && self.pending.is_empty();
        let r = self.plain(&run.tokens[from..to], nl, None, None, None);
        self.pf_last_state = false;
        self.dfeed_skip = false;
        self.dfeed_first = 0;
        self.prefetch = None;
        if r.is_err() {
            self.staged = None;
        }
        r?;
        run.advance()
    }

    /// KV-2: rows built ahead for a prefill launch that will not come.
    pub fn drop_staged(&mut self) {
        self.staged = None;
    }

    /// Q4-14: the greedy choice after the last launch's prompt.
    pub fn greedy_last(&mut self) -> Result<u32> {
        Ok(self.greedy_rows(1)?[0])
    }
}

#[cfg(test)]
mod last_state_tests {
    use super::*;

    #[test]
    fn pf_last_state_requires_nl0_and_stops_at_each_mark_and_segment_end() {
        let mut run = PrefillRun::plan(&[0; 51], &[32, 45], 16, 7).unwrap();
        assert_eq!(run.launch_output(16), (1, false));
        run.last_state = true;
        assert_eq!(run.launch_output(16), (1, false));
        run.nl0 = true;
        run.last_state = false;
        assert_eq!(run.launch_output(16), (0, false));
        run.last_state = true;
        let mut outputs = Vec::new();
        while !run.is_done() {
            let to = run.ends[run.at];
            outputs.push((to, run.launch_output(to)));
            run.advance().unwrap();
        }
        assert_eq!(outputs, [(16, (0, true)), (32, (0, false)), (45, (0, false)), (51, (1, false))]);
    }

    // Match Prefill::next_segment in the API. A cold anchor ends its own run. Only the
    // remainder has marks, expressed relative to the anchor rather than the prompt.
    fn preset_200k_eligible(start: usize) -> Vec<usize> {
        let preset = astral_core::settings::preset("qwen4-rtx4090@1").unwrap();
        let value = |key: &str| preset.values.iter().find(|(name, _)| *name == key).unwrap().1.parse::<usize>().unwrap();
        let (len, step) = (204_800, preset.tmax);
        let pc = PrefixCache::with_marks(value("ASTRAL_Q4_REUSE_CK"), step)
            .with_end(value("ASTRAL_Q4_REUSE_END"))
            .with_end_inner(value("ASTRAL_Q4_REUSE_END_IN") == 1)
            .with_end_inner_min(value("ASTRAL_Q4_REUSE_END_IN_MIN"));
        let mut marks = pc.mark_points(start, len);
        marks.extend(pc.end_point(start, len));
        assert_eq!((marks.len(), marks.last().copied()), (25, Some(204_544)));
        let offsets: Vec<_> = marks.iter().map(|&m| m - start).collect();
        let prompt = vec![0; len];
        let mut runs = Vec::new();
        if start > 0 {
            runs.push(PrefillRun::plan(&prompt[..start], &[], step, 0).unwrap());
        }
        runs.push(PrefillRun::plan(&prompt[start..], &offsets, step, start).unwrap());
        assert_eq!(runs.iter().map(|r| r.ends.len()).sum::<usize>(), 51);
        let mut eligible = Vec::new();
        for mut run in runs {
            run.nl0 = value("ASTRAL_Q4_PF_NL0") == 1;
            run.last_state = true;
            while !run.is_done() {
                let to = run.ends[run.at];
                let (nl, state_only) = run.launch_output(to);
                let mark = run.advance().unwrap();
                assert_eq!(nl, usize::from(run.is_done()));
                if state_only {
                    assert!(mark.is_none() && !run.is_done());
                    eligible.push(run.start + to);
                }
            }
        }
        eligible
    }

    #[test]
    fn pf_last_state_preset_200k_single_segment() {
        let eligible = preset_200k_eligible(0);
        assert_eq!(eligible.len(), 25);
        assert_eq!(eligible, (1..=49).step_by(2).map(|i| i * 4_096).collect::<Vec<_>>());
    }

    #[test]
    fn pf_last_state_preset_200k_cold_4096_anchor() {
        let eligible = preset_200k_eligible(4_096);
        assert_eq!(eligible.len(), 24);
        assert_eq!(eligible, (3..=49).step_by(2).map(|i| i * 4_096).collect::<Vec<_>>());
    }
}
