// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The prefill and the rounds of one request.

use super::*;

/// What a prefill launch came to.
pub(super) enum Launched {
    More,
    Done,
    /// Not made: a cancel, or the job gave way.
    Stopped,
}

/// A request's prefill, one launch at a time.
pub(super) struct Prefill {
    /// Q4-26 (`ASTRAL_Q4_PREFIX_POOL`): a prompt is prefilled to each end of its leading system turns that the state does not hold
    /// yet, one after another, and the state at each is stored as a shared prefix (when the pool has none of it), so that a new
    /// conversation of the same client starts from the longest it shares. A request that starts from the pool prefills the rest in
    /// the same launches as one that stored it.
    pub(super) anchors: Vec<usize>,
    pub(super) next: usize,
    /// Where the part being prefilled starts, its launches, and whether it is the last part (the rest of the prompt).
    pub(super) start: usize,
    pub(super) run: Option<PrefillRun>,
    pub(super) rest: bool,
    pub(super) endp: Option<usize>,
    pub(super) t0: Instant,
    /// The decode's prompt lookup, being made ([`Lookup::ahead`]).
    pub(super) lk: Option<std::thread::JoinHandle<Lookup>>,
}

/// Whether the decode of `job` runs speculative rounds.
fn speculates(s: &Session, job: &Job, k: Knobs) -> bool {
    job.use_draft && s.draft().is_some() && (job.sampling.is_none() || k.spec_sample)
}

/// The arguments of [`Lookup::new`] beside the prompt: n-gram, fewest and most tokens proposed, most tokens held. None without a lookup.
fn lookup_of(s: &Session, job: &Job, k: Knobs) -> Option<(usize, usize, usize, usize)> {
    let limit = (job.prompt.len() + job.max_tokens).min(s.capacity as usize);
    k.lookup.filter(|_| speculates(s, job, k)).map(|(n, min)| (n, min, (k.block - 1) as usize, limit))
}

impl Prefill {
    /// Of `job`'s prompt after its first `start` tokens, which the state holds.
    pub(super) fn new(park: Option<&Park>, job: &Job, start: usize) -> Self {
        let anchors = match park.filter(|p| p.pool_max > 0) {
            Some(p) if p.pool_first => spaced(job.anchors.iter().copied().filter(|&a| a < job.prompt.len()), p.pool_min),
            Some(p) => job.anchors.iter().copied().filter(|&a| a >= p.pool_min && a < job.prompt.len()).collect(),
            None => Vec::new(),
        };
        Prefill { anchors, next: 0, start, run: None, rest: false, endp: None, t0: Instant::now(), lk: None }
    }

    /// Starts making the decode's prompt lookup, once.
    pub(super) fn look_ahead(&mut self, s: &Session, job: &Job, k: Knobs) {
        if self.lk.is_none() {
            self.lk = lookup_of(s, job, k).and_then(|(n, min, cap, limit)| Lookup::ahead(n, min, cap, &job.prompt, limit));
        }
    }

    /// The exact prompt tokens left to prefill.
    pub(super) fn left(&self, prompt: usize) -> usize {
        prompt.saturating_sub(self.start + self.run.as_ref().map_or(0, PrefillRun::done))
    }

    pub(super) fn next_segment(&mut self, pc: &Option<PrefixCache>, job: &Job) -> (std::ops::Range<usize>, Vec<usize>) {
        while self.anchors.get(self.next).is_some_and(|&a| a <= self.start) {
            self.next += 1;
        }
        if let Some(&a) = self.anchors.get(self.next) {
            return (self.start..a, Vec::new());
        }
        self.rest = true;
        // Q4-21 (ASTRAL_Q4_REUSE_CK): a host checkpoint at each mark point, taken between the prefill's launches.
        // Q4-21 (ASTRAL_Q4_REUSE_END): and at the prefill's end point when it is not a grid point.
        let (start, len) = (self.start, job.prompt.len());
        let grid: Vec<usize> = pc.as_ref().map(|pc| pc.mark_points(start, len)).unwrap_or_default();
        self.endp = pc.as_ref().and_then(|pc| pc.end_point(start, len)).filter(|p| !grid.contains(p));
        let mut marks: Vec<usize> = grid.iter().copied().chain(self.endp).map(|m| m - start).collect();
        marks.sort_unstable();
        (start..len, marks)
    }

    pub(super) fn plan(&mut self, s: &Session, pc: &Option<PrefixCache>, job: &Job) -> Result<PrefillRun> {
        let (range, marks) = self.next_segment(pc, job);
        s.prefill_start(&job.prompt[range], &marks)
    }

    pub(super) fn launch(&mut self, s: &mut Session, pc: &mut Option<PrefixCache>, park: &mut Option<Park>, job: &Job, st: &mut Stats, gate: &dyn Fn(&Job, usize) -> bool) -> Result<Launched> {
        // Before each prefill launch: a cancel, or (Q4-25) the job giving way, with the exact prompt tokens left.
        let left = self.left(job.prompt.len());
        if job.cancel.load(Ordering::Relaxed) || gate(job, left) {
            s.drop_staged();
            return Ok(Launched::Stopped);
        }
        let mut run = match self.run.take() {
            Some(r) => r,
            None => self.plan(s, pc, job)?,
        };
        let mark = s.prefill_next(&mut run)?;
        if let (Some(o), Some(pc)) = (mark.filter(|_| self.rest), pc.as_mut()) {
            let at = self.start + o;
            let r = pc.mark(s, &job.prompt[..at], self.endp == Some(at));
            if r.is_err() {
                s.drop_staged();
            }
            r?;
        }
        if !run.is_done() {
            self.run = Some(run);
            return Ok(Launched::More);
        }
        if self.rest {
            return Ok(Launched::Done);
        }
        if let (Some(&a), Some(p)) = (self.anchors.get(self.next), park.as_mut()) {
            // The state at an anchor fewer than `pool_min` tokens before the next is not stored (that one holds almost all of it); the
            // prefill is split there all the same, so that every path to the rest runs the same launches.
            let keep = self.anchors.get(self.next + 1).is_none_or(|&n| n - a >= p.pool_min);
            let t = Instant::now();
            let stored = keep && p.store(s, &job.prompt[..a], job.salt)?;
            st.pool = if stored || st.pool == "stored" { "stored" } else { "split" };
            st.pool_ms += t.elapsed().as_secs_f64() * 1e3;
            self.start = a;
        }
        Ok(Launched::More)
    }
}

/// A request's decode, one round at a time: a plain step, or a speculative round (anchor and drafts verified in one launch).
pub(super) struct Decode {
    /// The last token sent, not in the state yet; the finish once the request is over.
    pub(super) t: u32,
    pub(super) fin: Option<&'static str>,
    /// None: greedy.
    pub(super) sp: Option<Sampling>,
    pub(super) spec: bool,
    /// Plain steps still to make before the speculative rounds (Q4-21 `ASTRAL_Q4_SPEC_SAMPLE_LEAD`).
    pub(super) lead: usize,
    pub(super) lk: Option<Lookup>,
    pub(super) td: Instant,
}

impl Decode {
    /// After the last launch of the prefill `p`: the first token.
    pub(super) fn start(s: &mut Session, pc: &mut Option<PrefixCache>, scratch: &mut SampleScratch, job: &Job, st: &mut Stats, k: Knobs, p: &mut Prefill) -> Result<Self> {
        let sp = job.sampling.map(|(temp, top_p, seed)| Sampling { temp, top_p, top_k: job.top_k, seed });
        let mut t = match &sp {
            None => s.greedy_last()?,
            Some(sp) => draw_row0(s, st, sp, k.gpu_sample, scratch)?,
        };
        if let Some(pc) = pc.as_mut() {
            pc.prefilled(s, &job.prompt)?;
        }
        st.prefill_ms = p.t0.elapsed().as_secs_f64() * 1e3;
        let td = Instant::now();
        let mut fin = emit(job, st, t);
        (t, fin) = go_on(s, job, st, (t, fin), sp.as_ref(), k.gpu_sample, scratch)?;
        let spec = speculates(s, job, k);
        st.mode = match (sp.is_some(), spec) {
            (true, true) => "spec-sampled",
            (true, false) => "plain-sampled",
            (false, true) => "spec",
            (false, false) => "plain",
        };
        let ahead = p.lk.take().and_then(|h| h.join().ok());
        let lk = ahead.or_else(|| lookup_of(s, job, k).map(|(n, min, cap, limit)| Lookup::new(n, min, cap, &job.prompt, limit)));
        let lead = if spec && sp.is_some() { k.spec_lead } else { 0 };
        Ok(Decode { t, fin, sp, spec, lead, lk, td })
    }

    pub(super) fn round(&mut self, s: &mut Session, park: &mut Option<Park>, scratch: &mut SampleScratch, job: &Job, st: &mut Stats, k: Knobs) -> Result<()> {
        round_room(park, s)?;
        let spec = self.spec && self.lead == 0;
        if s.committed() + if spec { k.block } else { 1 } > u64::from(s.capacity) {
            self.fin = Some("length");
            return Ok(());
        }
        if spec {
            return self.spec_round(s, scratch, job, st, k);
        }
        self.lead = self.lead.saturating_sub(1);
        self.t = match &self.sp {
            Some(sp) => sampled_step(s, st, sp, k.gpu_sample, self.t, scratch)?,
            None => s.step_greedy(self.t)?,
        };
        self.fin = emit(job, st, self.t);
        (self.t, self.fin) = go_on(s, job, st, (self.t, self.fin), self.sp.as_ref(), k.gpu_sample, scratch)?;
        Ok(())
    }

    fn spec_round(&mut self, s: &mut Session, scratch: &mut SampleScratch, job: &Job, st: &mut Stats, k: Knobs) -> Result<()> {
        let c0 = s.committed();
        let tp = st.round_log.is_some().then(Instant::now);
        let hit = self.lk.as_mut().and_then(|l| l.propose(&st.tokens));
        let looked = hit.is_some();
        let Guess { ids: drafts, dist, .. } = match (hit, k.draft_temp.zip(self.sp.as_ref())) {
            (Some(ids), _) => Guess { ids, ..Guess::default() },
            (None, Some((r, sp))) => s.propose_drawn(self.t, sp.draw(r, c0))?,
            (None, None) => Guess { ids: s.propose(self.t, None)?, ..Guess::default() },
        };
        let tv = tp.map(|_| Instant::now());
        let mut step = Vec::with_capacity(drafts.len() + 1);
        step.push(self.t);
        step.extend_from_slice(&drafts);
        let (acc, next) = match &self.sp {
            None => {
                let choice = s.verify_greedy(&step)?;
                let acc = drafts.iter().zip(&choice).take_while(|(d, c)| d == c).count();
                (acc, choice[acc])
            }
            Some(sp) => judge_rows(s, st, sp, k.gpu_sample, &Round { step: &step, dist: &dist, c0, limit: target_limit(job, st, &drafts) }, scratch)?,
        };
        self.t = next;
        let kept = emit_round(job, st, &drafts[..acc], next, &mut self.fin);
        s.commit(kept)?;
        // The last token sent when the thinking budget ended the round.
        let last = if kept < acc { drafts[kept] } else { next };
        st.rounds += 1;
        st.accepted += acc;
        log_round(st, c0, drafts, acc, kept, looked, tp, tv);
        if self.fin.is_some() {
            (self.t, self.fin) = go_on(s, job, st, (last, self.fin), self.sp.as_ref(), k.gpu_sample, scratch)?;
        }
        Ok(())
    }
}
