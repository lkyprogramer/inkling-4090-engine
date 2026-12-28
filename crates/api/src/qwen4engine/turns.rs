// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Several conversations at once: whose turn it is, and rounds they share.

use super::*;

// A full 4096-row prefill can occupy the worker for over 300 ms. Give a new
// interactive decode a short opening before a large launch, without splitting
// the launch or changing the model's arithmetic.
const LARGE_PREFILL: usize = 2048;
const DECODE_OPENING: Duration = Duration::from_millis(384);

/// KV-2: whose turn it is among the running requests. Time is shared by class first (interactive `share`, background the rest, while both
/// have one that can run), then evenly within a class, a prefill counting half (its launch is some forty rounds long, and until its
/// end its client sees nothing).
pub(super) struct Turns {
    pub(super) max: usize,
    pub(super) share: f64,
    /// Time each class used over its share (interactive, background).
    pub(super) vt: [f64; 2],
    pub(super) ids: u64,
    /// A background request waits for lanes that have no host copy yet ([`write_ahead`]); and none can be written between the turns, so
    /// that they are copied at once.
    pub(super) short: Cell<bool>,
    pub(super) at_once: bool,
    /// MiB of the moves queued for a round of 8 ms (`ASTRAL_Q4_SESSIONS_MOVE`).
    pub(super) pace: usize,
    /// When the last turn ended.
    pub(super) last: Option<Instant>,
    /// KV-3: the rows of a merged verify (0: rounds are not merged), and the background requests in one beside an interactive one.
    pub(super) merge: usize,
    pub(super) side: usize,
}

/// KV-2: a running request to choose from: its class, the time it used over its weight, and in its prefill the prompt tokens left and how
/// long ago it was queued.
pub(super) struct Turn {
    pub(super) class: Class,
    pub(super) vt: f64,
    pub(super) prefill: Option<(usize, Duration)>,
    /// Restored state has to be opened before we know how many tokens can be reused.
    pub(super) restoring: bool,
    /// This interactive decoder just started and the worker can run large prefills.
    pub(super) opening: bool,
}

impl Turns {
    /// The index in `t` of the next one to run. One prefill per class goes on at a time, the one the queue's rule picks.
    pub(super) fn next(&mut self, t: &[Turn]) -> Option<usize> {
        let has = |c: Class| t.iter().any(|x| x.class == c);
        let class = match (has(Class::Interactive), has(Class::Background)) {
            (true, true) if self.vt[0] <= self.vt[1] => Class::Interactive,
            (_, true) => Class::Background,
            (true, false) => Class::Interactive,
            (false, false) => return None,
        };
        // A class with nothing to run saves up no time.
        if !has(Class::Interactive) {
            self.vt[0] = self.vt[0].max(self.vt[1]);
        }
        if !has(Class::Background) {
            self.vt[1] = self.vt[1].max(self.vt[0]);
        }
        let winner = Self::head(t, class)?;
        // A prefill in flight cannot yield. Let the interactive head decode first,
        // but never let a fresh arrival reset the whole class's lead. Virtual time
        // is service / share, so multiplying the gap by share recovers worker ms.
        // charge and charge_batch still account for every round at its full cost.
        if class == Class::Background
            && !t[winner].restoring
            && t[winner].prefill.is_some_and(|(left, _)| left >= LARGE_PREFILL)
            && (self.vt[0] - self.vt[1]) * self.share < DECODE_OPENING.as_millis() as f64
            && t.iter().any(|x| x.opening)
            && let Some(i) = Self::head(t, Class::Interactive)
            && t[i].prefill.is_none()
        {
            return Some(i);
        }
        Some(winner)
    }

    fn head(t: &[Turn], class: Class) -> Option<usize> {
        let of = |prefill: bool| t.iter().enumerate().filter(move |(_, x)| x.class == class && x.prefill.is_some() == prefill);
        let (at, w): (Vec<usize>, Vec<Waiting>) = of(true).filter_map(|(i, x)| x.prefill.map(|(cost, waited)| (i, Waiting { class, cost, waited }))).unzip();
        let first = engine::pick(&w).map(|k| at[k]);
        first.into_iter().chain(of(false).map(|(i, _)| i)).min_by(|&a, &b| t[a].vt.total_cmp(&t[b].vt))
    }

    /// In a mixed verify both classes ran regardless of who won the turn. Advance both
    /// clocks equally, preserving the debt from turns that actually offered a choice.
    fn charge_batch(&mut self, mixed: bool, class: Class, part: f64) -> f64 {
        if !mixed {
            return self.charge(class, false, part);
        }
        self.vt[0] += part;
        self.vt[1] += part;
        part
    }

    /// Counts `ms` of one of `class`; returns what its own time grows by.
    pub(super) fn charge(&mut self, class: Class, prefill: bool, ms: f64) -> f64 {
        match class {
            Class::Interactive => self.vt[0] += ms / self.share,
            Class::Background => self.vt[1] += ms / (1.0 - self.share),
        }
        if prefill {
            ms / 2.0
        } else {
            ms
        }
    }
}

/// KV-2 (`ASTRAL_Q4_SESSIONS`): runs the jobs, up to [`Turns::max`] at once. Every request keeps its state in the block pool and its part of
/// the prefix cache; a turn is one prefill launch or one decode round on the session with that state exchanged in, so each computes
/// exactly what it computes alone. Alone, a request exchanges nothing.
pub(super) fn serve_turns(b: &mut Backend, rx: &JobReceiver) {
    let mut run: Vec<Active> = Vec::new();
    loop {
        if run.is_empty() {
            if let Some(Err(e)) = b.park.as_mut().map(Park::stop_out) {
                eprintln!("astral: {e}");
            }
            reap_failed_copies(b);
            let job = match wait_job(b, rx) {
                Ok(Some(job)) => job,
                Ok(None) => continue,
                Err(_) => return,
            };
            if over_already(b, &job) {
                continue;
            }
            let mut a = new_turn(b, &run, job);
            match begin(b, &mut a) {
                Ok(()) => run.push(a),
                Err(e) => {
                    finish(b, &mut a, Err(e));
                    after_job(b, rx);
                    continue;
                }
            }
        } else if let Err(e) = b.s.check_kv_range() {
            eprintln!("astral: stopping worker: {e}");
            let msg = format!("stopping worker: {e}");
            while let Some(id) = run.iter().find(|a| matches!(a.place, Place::Coming(_) | Place::Leaving(_))).map(|a| a.id) {
                end_turns(b, rx, &mut run, id, Err(AstralError::Invalid(msg.clone())));
            }
            return;
        }
        while let Some(id) = run.iter().find(|a| a.job.cancel.load(Ordering::Relaxed)).map(|a| a.id) {
            end_turns(b, rx, &mut run, id, Ok("cancelled"));
        }
        back_from_host(b, rx, &mut run);
        admit(b, rx, &mut run);
        if run.iter().any(runs) {
            let ms = take_turn(b, rx, &mut run);
            move_along(b, rx, &mut run, ms);
            if let Err(e) = write_ahead(b, &run) {
                eprintln!("astral: a copy to the host between the turns failed ({e})");
            }
        } else {
            // Nothing to run meanwhile: the copies all at once.
            move_along(b, rx, &mut run, f64::INFINITY);
        }
        if let Some(t) = b.turns.as_mut() {
            t.last = (!run.is_empty()).then_some(t.last).flatten();
        }
    }
}

/// KV-2: `job` as a running request beside `run`: it starts level with the one of its class that used the least time.
pub(super) fn new_turn(b: &mut Backend, run: &[Active], job: Job) -> Active {
    let mut a = Active::new(b, job);
    if let Some(t) = b.turns.as_mut() {
        t.ids += 1;
        a.id = t.ids;
    }
    a.vt = level(run, a.job.class);
    a
}

/// KV-2: ends a request whose state is gone or was never the session's.
pub(super) fn drop_turn(b: &Backend, a: Active, result: Result<&'static str>) {
    trace_end(b, &a.job, result.as_ref().ok().copied().unwrap_or("error"), &a.st, 0);
    if let Err(e) = result {
        eprintln!("astral: a request failed without a state: {e}");
        let _ = a.job.tx.send(Event::Error(e.to_string()));
    }
}

/// KV-2: one launch or one round of the request whose turn it is; its milliseconds.
fn take_turn(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>) -> f64 {
    let large_launch_possible = run.len() > 1 && b.s.tmax() >= LARGE_PREFILL;
    let (ids, t): (Vec<u64>, Vec<Turn>) = run
        .iter()
        .filter(|a| runs(a))
        .map(|a| {
            let (prefill, opening) = match &a.ph {
                Phase::Prefill(p) => (Some((p.left(a.job.prompt.len()), a.job.queued.elapsed())), false),
                Phase::Decode(d) => (None, large_launch_possible && a.job.class == Class::Interactive && d.td.elapsed() < DECODE_OPENING),
            };
            (a.id, Turn { class: a.job.class, vt: a.vt, prefill, restoring: !a.opened, opening })
        })
        .unzip();
    let Some(mut id) = b.turns.as_mut().and_then(|x| x.next(&t)).map(|i| ids[i]) else { return 0.0 };
    match company(b, run, id) {
        Company::Alone => {}
        Company::First(one) => id = one,
        Company::These(ids) => return merged_turn(b, rx, run, &ids),
    }
    let Some((class, prefill)) = prepare(b, rx, run, id) else { return 0.0 };
    let n = run.len();
    let moving = b.park.as_ref().is_some_and(|p| p.out.is_some()) || run.iter().any(|a| matches!(a.place, Place::Coming(_)));
    let t = Instant::now();
    if let Some(l) = b.turns.as_ref().and_then(|x| x.last) {
        let between = t.duration_since(l).as_secs_f64() * 1e3;
        for a in run.iter_mut().filter(|a| a.st.turns > 0) {
            a.st.between_ms = a.st.between_ms.max(between);
        }
    }
    // KV-3: a launch of this one alone writes over the rows the others' states or draft contexts still lack.
    let r = settle_aside(b, run);
    let Some(a) = run.iter_mut().find(|a| a.id == id) else { return 0.0 };
    a.st.now_moving = moving;
    let r = r.and_then(|()| advance(b, a, &|_, _| false));
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let st = &mut a.st;
    (st.turns, st.sessions) = (st.turns + 1, st.sessions.max(n));
    *(if prefill { &mut st.own_ms.0 } else { &mut st.own_ms.1 }) += ms;
    if !prefill {
        let m = &mut st.moving[usize::from(!moving)];
        *m = (m.0 + 1, m.1 + ms);
    }
    if let Some(x) = b.turns.as_mut() {
        a.vt += x.charge(class, prefill, ms);
        x.last = Some(Instant::now());
    }
    match r {
        Ok(None) => {}
        Ok(Some(f)) => end_turns(b, rx, run, id, Ok(f)),
        Err(e) => end_turns(b, rx, run, id, Err(e)),
    }
    ms
}

/// KV-3: who shares the next decode round with the request whose turn it is.
pub(super) enum Company {
    Alone,
    /// This one runs alone first: its rows have to grow.
    First(u64),
    These(Vec<u64>),
}

/// A mixed round may freeze the class gap only if both classes' next decoders run.
/// Otherwise the omitted head (plain, in its lead, or near capacity) needs a solo turn.
fn covers_heads(winner: u64, other: Option<u64>, members: &[u64]) -> bool {
    members.contains(&winner) && other.is_none_or(|id| members.contains(&id))
}

/// KV-3 (`ASTRAL_Q4_MERGE`): the requests whose rounds go into one verify with `id`'s: every one that decodes in speculative rounds, but
/// at most [`Turns::side`] background ones beside an interactive one (those that used the least time). While a prefill waits for turns only
/// those of `id`'s class: the interactive ones then keep their share of the time to themselves.
fn company(b: &Backend, run: &[Active], id: u64) -> Company {
    let Some((t, me)) = b.turns.as_ref().filter(|t| t.merge > 0).zip(run.iter().find(|a| a.id == id)) else { return Company::Alone };
    let (block, cap) = (b.block, b.s.capacity as usize);
    let at = |a: &Active| match &a.place {
        Place::Here => Some((b.s.committed() as usize, b.s.rows_ready())),
        Place::Aside(k) => Some((k.slot.pos() as usize, k.slot.rows_ready())),
        _ => None,
    };
    let able = |a: &Active| matches!(&a.ph, Phase::Decode(d) if d.spec && d.lead == 0) && at(a).is_some_and(|(p, _)| p + block <= cap);
    if !able(me) {
        return Company::Alone;
    }
    let waits = run.iter().any(|a| runs(a) && matches!(a.ph, Phase::Prefill(_)));
    let mut with: Vec<&Active> = run.iter().filter(|a| able(a) && (!waits || a.job.class == me.job.class)).collect();
    with.sort_by(|a, b| a.job.class.cmp(&b.job.class).then(a.vt.total_cmp(&b.vt)));
    let main = with.iter().filter(|a| a.job.class == Class::Interactive).count();
    if main > 0 {
        with.truncate(main + t.side);
    }
    with.truncate(t.merge);
    if with.len() < 2 {
        return Company::Alone;
    }
    let members: Vec<_> = with.iter().map(|a| a.id).collect();
    let other = if with.iter().any(|a| a.job.class != me.job.class) { run.iter().filter(|a| runs(a) && a.job.class != me.job.class).min_by(|a, b| a.vt.total_cmp(&b.vt)).map(|a| a.id) } else { None };
    if !covers_heads(id, other, &members) {
        return Company::Alone;
    }
    // Rows are mapped in a round of its own ([`take_turn`]): at once when few are left, now and then while copies can still make room.
    let short = |a: &&&Active| at(a).is_some_and(|(p, r)| r < (p + ROWS_ROUND).min(cap) || (r < (p + ROWS_AHEAD / 2).min(cap) && a.st.rounds.is_multiple_of(64)));
    if let Some(a) = with.iter().find(short) {
        return Company::First(a.id);
    }
    Company::These(members)
}

/// KV-3: one request in a merged round.
pub(super) struct Part {
    // Closing a budget can reorder or remove active requests. Only the ID survives activation.
    id: u64,
    /// Its index among the running ones, and its state (None: the session's own).
    pub(super) i: usize,
    pub(super) kept: Option<Box<Kept>>,
    pub(super) c0: u64,
    /// The anchor, then the drafts to verify (empty: it only gets its state's updates).
    pub(super) step: Vec<u32>,
    chance: Vec<f32>,
    pub(super) dist: Vec<Vec<(u32, f64)>>,
    pub(super) looked: bool,
    pub(super) acc: usize,
    invalid_target: bool,
    pub(super) left: usize,
    pub(super) propose: Duration,
}

/// KV-3: how many of the drafts of each (their chances to be right so far, the most likely first in each) go into a verify of `rows` rows:
/// every one's anchor, then the likeliest drafts, an interactive one's before a background one's.
pub(super) fn share_rows(rows: usize, of: &[(bool, &[f32])]) -> Vec<usize> {
    let mut n = vec![0usize; of.len()];
    for _ in of.len()..rows {
        let best = of.iter().enumerate().filter_map(|(i, (main, c))| c.get(n[i]).map(|&p| (*main, p, i))).max_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(b.2.cmp(&a.2)));
        let Some((_, _, i)) = best else { break };
        n[i] += 1;
    }
    n
}

/// KV-3: how many of `rows` further rows of a proposal each gets, by its class (true: interactive) and how often its drafts were right
/// lately (q: its k-th draft counts q^k, an interactive one's double).
pub(super) fn block_rows(rows: usize, of: &[(bool, f32)]) -> Vec<usize> {
    let mut n = vec![0usize; of.len()];
    for _ in 0..rows {
        let worth = |i: usize| of[i].1.clamp(0.05, 0.98).powi(n[i] as i32 + 1) * if of[i].0 { 2.0 } else { 1.0 };
        let Some(i) = (0..of.len()).max_by(|&a, &b| worth(a).total_cmp(&worth(b)).then(b.cmp(&a))) else { break };
        n[i] += 1;
    }
    n
}

/// KV-3: one decode round of the requests `ids` in one verify; its milliseconds.
fn merged_turn(b: &mut Backend, rx: &JobReceiver, run: &mut Vec<Active>, ids: &[u64]) -> f64 {
    let n = run.len();
    let moving = b.park.as_ref().is_some_and(|p| p.out.is_some()) || run.iter().any(|a| matches!(a.place, Place::Coming(_)));
    let t = Instant::now();
    if let Some(l) = b.turns.as_ref().and_then(|x| x.last) {
        let between = t.duration_since(l).as_secs_f64() * 1e3;
        for a in run.iter_mut().filter(|a| a.st.turns > 0) {
            a.st.between_ms = a.st.between_ms.max(between);
        }
    }
    let left = settle_left(b, run);
    // Their states are taken out of their places for the round.
    let mut parts: Vec<Part> = Vec::with_capacity(run.len());
    for (i, a) in run.iter_mut().enumerate() {
        let member = ids.contains(&a.id);
        let (lacks, c0) = match &a.place {
            Place::Here => (b.s.lacks(), b.s.committed()),
            Place::Aside(k) => (k.slot.lacks(), u64::from(k.slot.pos())),
            _ => continue,
        };
        if !member && !lacks {
            continue;
        }
        let kept = match std::mem::replace(&mut a.place, Place::Here) {
            Place::Aside(k) => Some(k),
            _ => None,
        };
        a.st.now_moving = moving;
        let step = match &a.ph {
            Phase::Decode(d) if member => vec![d.t],
            _ => Vec::new(),
        };
        parts.push(Part { id: a.id, i, kept, c0, step, chance: Vec::new(), dist: Vec::new(), looked: false, acc: 0, invalid_target: false, left: 0, propose: Duration::ZERO });
    }
    let r = left.and_then(|()| merged_round(b, run, &mut parts));
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let rows: usize = parts.iter().map(|p| p.step.len()).sum();
    let mut classes = parts.iter().filter(|p| !p.step.is_empty()).map(|p| run[p.i].job.class);
    let mixed = classes.next().is_some_and(|first| classes.any(|c| c != first));
    for p in parts.iter_mut() {
        let a = &mut run[p.i];
        if let Some(k) = p.kept.take() {
            a.place = Place::Aside(k);
        }
        if p.step.is_empty() {
            continue;
        }
        let part = ms * p.step.len() as f64 / rows.max(1) as f64;
        let st = &mut a.st;
        (st.turns, st.sessions) = (st.turns + 1, st.sessions.max(n));
        st.own_ms.1 += ms;
        st.merged_ms += ms;
        st.merged_part_ms += part;
        let m = &mut st.moving[usize::from(!moving)];
        *m = (m.0 + 1, m.1 + ms);
        if let Some(x) = b.turns.as_mut() {
            a.vt += x.charge_batch(mixed, a.job.class, part);
        }
    }
    if let Some(x) = b.turns.as_mut() {
        x.last = Some(Instant::now());
    }
    let over = match r {
        Ok(()) => close_members(&parts, |id| close_after(b, run, id)),
        // Every state in it is undefined: the session's own first, so that the others can take the session over to end.
        Err(e) => {
            let mut of: Vec<(bool, u64)> = parts.iter().map(|p| (!matches!(run[p.i].place, Place::Here), p.id)).collect();
            of.sort_unstable();
            of.into_iter().map(|(_, id)| (id, Err(AstralError::Invalid(format!("a round of several requests failed: {e}"))))).collect()
        }
    };
    for (id, f) in over {
        end_turns(b, rx, run, id, f);
    }
    ms
}

fn close_members(parts: &[Part], mut close: impl FnMut(u64) -> Result<Option<&'static str>>) -> Vec<(u64, Result<&'static str>)> {
    parts
        .iter()
        .filter(|p| !p.step.is_empty())
        .filter_map(|p| {
            let finish = if p.invalid_target { Err(invalid_target()) } else { close(p.id) };
            finish.transpose().map(|result| (p.id, result))
        })
        .collect()
}

#[test]
fn budget_activation_cannot_redirect_a_peers_finish_or_error() {
    for invalid in [false, true] {
        let parts: Vec<_> = [11, 22, 33]
            .into_iter()
            .enumerate()
            .map(|(i, id)| Part {
                i,
                id,
                kept: None,
                c0: 0,
                step: if i == 2 { vec![] } else { vec![1] },
                chance: vec![],
                dist: vec![],
                looked: false,
                acc: 0,
                invalid_target: invalid && i == 1,
                left: 0,
                propose: Duration::ZERO,
            })
            .collect();
        let mut run = vec![11, 22, 33];
        let over = close_members(&parts, |id| {
            if id == 11 {
                assert_eq!(run.remove(0), 11);
                run.push(id);
                Ok(None)
            } else {
                assert!(!invalid);
                assert_eq!(id, 22);
                Ok(Some("length"))
            }
        });
        assert_eq!(over.len(), 1);
        assert_eq!(over[0].0, 22);
        if invalid {
            assert!(over[0].1.is_err());
        } else {
            assert_eq!(*over[0].1.as_ref().unwrap(), "length");
        }
    }
}

/// KV-3: after a merged round: the closing text of a request whose thinking budget it spent ([`force_close`]); the finish of one that is over.
fn close_after(b: &mut Backend, run: &mut Vec<Active>, id: u64) -> Result<Option<&'static str>> {
    let fin = |a: &Active| match &a.ph {
        Phase::Decode(d) => (d.fin, d.t),
        Phase::Prefill(_) => (None, 0),
    };
    let Some((f, last)) = index(run, id).map(|i| fin(&run[i])) else { return Ok(None) };
    if f == Some("budget") {
        if !activate(b, run, id) {
            return Ok(None);
        }
        settle_aside(b, run)?;
        let Some(a) = run.iter_mut().find(|a| a.id == id) else { return Ok(None) };
        if let Phase::Decode(d) = &mut a.ph {
            let closed = force_close(&mut b.s, &a.job, &mut a.st, last, d.sp.as_ref(), b.gpu_sample, &mut b.sample_scratch);
            (d.t, d.fin) = account_reads(&mut a.st, closed)?;
        }
    }
    let Some(a) = run.iter_mut().find(|a| a.id == id) else { return Ok(None) };
    let Phase::Decode(d) = &a.ph else { return Ok(None) };
    if d.fin.is_some() {
        a.st.decode_ms = d.td.elapsed().as_secs_f64() * 1e3;
    }
    Ok(d.fin)
}

/// KV-3: proposes, verifies all rows at once, then judges, sends and commits each request's.
fn merged_round(b: &mut Backend, run: &mut [Active], parts: &mut [Part]) -> Result<()> {
    let most = b.turns.as_ref().map_or(0, |t| t.merge);
    let (gpu, temp) = (b.gpu_sample, b.draft_temp);
    let s = &mut b.s;
    let members = parts.iter().filter(|p| !p.step.is_empty()).count();
    // The interactive ones propose first; the others only while rows are left.
    let mut order: Vec<usize> = (0..parts.len()).filter(|&j| !parts[j].step.is_empty()).collect();
    order.sort_by(|&x, &y| run[parts[x].i].job.class.cmp(&run[parts[y].i].job.class).then(run[parts[x].i].vt.total_cmp(&run[parts[y].i].vt)));
    let mut spare = most.saturating_sub(members);
    let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); parts.len()];
    let one = s.proposes_shares();
    if one {
        // One proposal for all: its rows are shared out before it by how often each one's drafts were right lately. The prompt lookup's
        // hits come first.
        let t = Instant::now();
        let mut rows = vec![0usize; parts.len()];
        for &j in &order {
            let a = &mut run[parts[j].i];
            let Phase::Decode(d) = &mut a.ph else { continue };
            match d.lk.as_mut().and_then(|l| l.propose(&a.st.tokens)) {
                Some(h) => {
                    parts[j].looked = true;
                    parts[j].chance = (1..=h.len()).map(|k| 0.9f32.powi(k as i32)).collect();
                    drafts[j] = h;
                }
                None => rows[j] = 1,
            }
        }
        let hits: usize = order.iter().map(|&j| drafts[j].len().min(if run[parts[j].i].job.class == Class::Interactive { most } else { 1 })).sum();
        let left = spare.saturating_sub(hits);
        let who: Vec<usize> = order.iter().copied().filter(|&j| rows[j] == 1).collect();
        let of: Vec<(bool, f32)> = who.iter().map(|&j| (run[parts[j].i].job.class == Class::Interactive, run[parts[j].i].st.right.unwrap_or(0.75))).collect();
        for (&j, n) in who.iter().zip(block_rows(left, &of)) {
            rows[j] += n;
        }
        let draws: Vec<Draw> = parts
            .iter()
            .map(|p| match (temp, &run[p.i].ph) {
                (Some(r), Phase::Decode(Decode { sp: Some(sp), .. })) => sp.draw(r, p.c0),
                _ => Draw::default(),
            })
            .collect();
        let mut shares: Vec<Share<'_>> = parts.iter_mut().map(|p| Share { slot: p.kept.as_mut().map(|k| &mut k.slot), tokens: &p.step }).collect();
        let got = s.propose_shares(&mut shares, &rows, &draws)?;
        drop(shares);
        for (j, g) in got.into_iter().enumerate().filter(|(j, _)| rows[*j] > 1) {
            (drafts[j], parts[j].chance, parts[j].dist) = (g.ids, g.chance, g.dist);
        }
        for &j in &order {
            parts[j].propose = t.elapsed();
        }
    }
    for &j in order.iter().filter(|_| !one) {
        if spare == 0 {
            break;
        }
        let p = &mut parts[j];
        let a = &mut run[p.i];
        let Phase::Decode(d) = &mut a.ph else { continue };
        let t = Instant::now();
        let hit = d.lk.as_mut().and_then(|l| l.propose(&a.st.tokens));
        p.looked = hit.is_some();
        (drafts[j], p.chance) = match hit {
            // A lookup hit is right more often than the draft's guesses.
            Some(h) => {
                let c = (1..=h.len()).map(|k| 0.9f32.powi(k as i32)).collect();
                (h, c)
            }
            None => s.propose_for(p.kept.as_mut().map(|k| &mut k.slot), d.t)?,
        };
        p.propose = t.elapsed();
        if run[p.i].job.class == Class::Interactive {
            spare = spare.saturating_sub(drafts[j].len());
        }
    }
    let of: Vec<(bool, &[f32])> = order.iter().map(|&j| (run[parts[j].i].job.class == Class::Interactive, parts[j].chance.as_slice())).collect();
    let take = share_rows(most, &of);
    for (&j, k) in order.iter().zip(take) {
        parts[j].left = drafts[j].len() - k;
        parts[j].step.extend_from_slice(&drafts[j][..k]);
    }
    // Candidates for the widest span and top_k among them; each row's are then cut to its own request's.
    let sps = |a: &Active| match &a.ph {
        Phase::Decode(d) => d.sp.as_ref().map(|sp| (sp.span(), sp.top_k as usize)),
        Phase::Prefill(_) => None,
    };
    let asked: Vec<(f32, usize)> = order.iter().filter_map(|&j| sps(&run[parts[j].i])).collect();
    let span = asked.iter().map(|a| a.0).fold(0.0, f32::max);
    let top_k = if asked.iter().any(|a| a.1 == 0) { 0 } else { asked.iter().map(|a| a.1).max().unwrap_or(0) };
    if gpu && !asked.is_empty() {
        s.expect_cands(span, top_k);
    }
    let tv = Instant::now();
    let mut shares: Vec<Share<'_>> = parts.iter_mut().map(|p| Share { slot: p.kept.as_mut().map(|k| &mut k.slot), tokens: &p.step }).collect();
    let verified = s.verify_shares(&mut shares);
    drop(shares);
    for (index, p) in parts.iter().enumerate() {
        add_host_rows(&mut run[p.i].st.host_rows, s.share_host_rows(index));
    }
    let rows = verified?;
    let found = if gpu && !asked.is_empty() { Some(s.cand_rows(rows, span, top_k)?) } else { None };
    let choice = if order.iter().any(|&j| sps(&run[parts[j].i]).is_none()) { s.choices(rows)? } else { Vec::new() };
    let mut r0 = 0;
    for (j, p) in parts.iter_mut().enumerate() {
        let (at, t) = (r0, p.step.len());
        r0 += t;
        if t == 0 {
            continue;
        }
        let Active { job, st, ph: Phase::Decode(d), .. } = &mut run[p.i] else { continue };
        let ds = &p.step[1..];
        let (acc, next) = match &d.sp {
            None => {
                let c = &choice[at..at + t];
                let acc = ds.iter().zip(c).take_while(|(d, c)| d == c).count();
                (acc, c[acc])
            }
            Some(sp) => {
                let round = Round { step: &p.step, dist: &p.dist, c0: p.c0, limit: target_limit(job, st, ds) };
                let Some(pair) = judge_found(s, st, sp, found.as_deref().map(|f| &f[at..at + t]), at, &round, &mut b.sample_scratch)? else {
                    let mut share = Share { slot: p.kept.as_mut().map(|k| &mut k.slot), tokens: &p.step };
                    s.commit_share(j, &mut share, 0)?;
                    p.invalid_target = true;
                    continue;
                };
                pair
            }
        };
        d.t = next;
        let kept = emit_round(job, st, &ds[..acc], next, &mut d.fin);
        let mut share = Share { slot: p.kept.as_mut().map(|k| &mut k.slot), tokens: &p.step };
        s.commit_share(j, &mut share, kept)?;
        if d.fin == Some("budget") {
            // The closing text follows this token ([`close_after`]).
            d.t = if kept < acc { ds[kept] } else { next };
        }
        p.acc = acc;
        if !ds.is_empty() {
            let q = acc as f32 / (acc + usize::from(acc < ds.len())) as f32;
            st.right = Some(st.right.map_or(q, |r| 0.9 * r + 0.1 * q));
        }
        st.rounds += 1;
        st.accepted += acc;
        let m = &mut st.merged;
        *m = (m.0 + 1, m.1 + members, m.2 + rows, m.3 + p.left);
        log_round(st, p.c0, ds.to_vec(), acc, kept, p.looked, tv.checked_sub(p.propose), Some(tv));
    }
    Ok(())
}

#[test]
fn mixed_rounds_leave_no_debt_when_a_prefill_splits_the_batch() {
    use super::Class::{Background, Interactive};
    for rows in [4, 5, 7, 1] {
        let mut x = Turns { max: 4, share: 0.65, vt: [0.0; 2], ids: 0, short: Cell::new(false), at_once: false, pace: 4, last: None, merge: 0, side: 2 };
        let mut t = [Turn { class: Interactive, vt: 0.0, prefill: None, restoring: false, opening: false }, Turn { class: Background, vt: 0.0, prefill: None, restoring: false, opening: false }];
        for _ in 0..1000 {
            assert!(x.next(&t).is_some());
            t[0].vt += x.charge_batch(true, Interactive, rows as f64);
            t[1].vt += x.charge_batch(true, Background, (8 - rows) as f64);
        }
        assert_eq!(t[0].vt + t[1].vt, 8000.0);
        t[1].prefill = Some((4096, Duration::ZERO));
        let mut served = [0usize; 2];
        for n in 0..1000 {
            let i = x.next(&t).unwrap();
            if n == 1 {
                assert_eq!(served[0], 1);
                assert_eq!(i, 1);
            }
            served[i] += 1;
            t[i].vt += x.charge(t[i].class, i == 1, 8.0);
        }
        assert!(served[0].abs_diff(650) <= 1);
        assert_eq!(x.next(&t[..1]), Some(0));
        assert!(x.vt[1] >= x.vt[0]);
    }
}

#[test]
fn mixed_pair_cannot_starve_a_third_unmergeable_decoder() {
    use super::Class::{Background, Interactive};
    for classes in [[Interactive, Background, Background], [Background, Interactive, Interactive]] {
        let mut x = Turns { max: 3, share: 0.65, vt: [0.0; 2], ids: 0, short: Cell::new(false), at_once: false, pace: 4, last: None, merge: 2, side: 1 };
        let mut t = classes.map(|class| Turn { class, vt: 0.0, prefill: None, restoring: false, opening: false });
        let mut missed = [0; 3];
        let mut batches = 0;
        for _ in 0..1000 {
            let i = x.next(&t).unwrap();
            let other = (0..3).filter(|&j| classes[j] != classes[i]).min_by(|&a, &b| t[a].vt.total_cmp(&t[b].vt));
            let mixed = covers_heads(i as u64, other.map(|j| j as u64), &[0, 1]);
            batches += usize::from(mixed);
            for j in 0..3 {
                if mixed && j < 2 {
                    t[j].vt += x.charge_batch(true, classes[j], 4.0);
                } else if !mixed && j == i {
                    t[j].vt += x.charge(classes[j], false, 8.0);
                } else {
                    missed[j] += 1;
                    assert!(missed[j] <= 8, "request {j} starved");
                    continue;
                }
                missed[j] = 0;
            }
        }
        assert!(batches > 0);
    }
}

#[test]
fn two_interactive_slots_cannot_displace_the_background_winner() {
    let mut x = Turns { max: 3, share: 0.65, vt: [8.0, 0.0], ids: 0, short: Cell::new(false), at_once: false, pace: 4, last: None, merge: 2, side: 1 };
    let t = [Class::Interactive, Class::Interactive, Class::Background].map(|class| Turn { class, vt: 0.0, prefill: None, restoring: false, opening: false });
    let winner = x.next(&t).unwrap();
    assert_eq!(winner, 2);
    assert!(!covers_heads(winner as u64, None, &[0, 1]));
}

// The competing requests used to run short prefill -> 4096-row prefill -> decode.
// Use the measured costs, including the prefill charge before the first token.
#[test]
fn opening_decode_gets_a_bounded_head_start_before_a_long_background_prefill() {
    use super::Class::{Background, Interactive};
    let mut x = Turns { max: 4, share: 0.65, vt: [0.0, 16.0], ids: 0, short: Cell::new(false), at_once: false, pace: 4, last: None, merge: 8, side: 1 };
    let mut t = [
        Turn { class: Interactive, vt: 0.0, prefill: Some((120, Duration::ZERO)), restoring: false, opening: false },
        Turn { class: Background, vt: 0.0, prefill: Some((5187, Duration::ZERO)), restoring: false, opening: false },
    ];
    assert_eq!(x.next(&t), Some(0));
    t[0].vt += x.charge(Interactive, true, 42.0);
    t[0].prefill = None;
    t[0].opening = true;
    // The 96-token probe needed up to 282 ms of decoding alongside an existing stream.
    for _ in 0..37 {
        assert_eq!(x.next(&t), Some(0));
        t[0].vt += x.charge(Interactive, false, 8.0);
    }
    // Renewing the opening on every turn cannot extend the class lead indefinitely.
    let mut advanced = 0;
    while x.next(&t) == Some(0) {
        t[0].vt += x.charge(Interactive, false, 8.0);
        advanced += 1;
        assert!(advanced <= 8);
    }
    assert_eq!(x.next(&t), Some(1));
    let mut service = [0.0; 2];
    for _ in 0..4000 {
        let i = x.next(&t).unwrap();
        let ms = if i == 0 { 8.0 } else { 315.0 };
        t[i].vt += x.charge(t[i].class, i == 1, ms);
        service[i] += ms;
    }
    assert!((service[0] / (service[0] + service[1]) - x.share).abs() < 0.01);
}

#[test]
fn opening_priority_does_not_displace_other_heads_or_revive_old_streams() {
    use super::Class::{Background, Interactive};
    let mut x = Turns { max: 4, share: 0.65, vt: [50.0, 0.0], ids: 0, short: Cell::new(false), at_once: false, pace: 4, last: None, merge: 8, side: 1 };
    let mut t = [
        Turn { class: Background, vt: 0.0, prefill: Some((4096, Duration::ZERO)), restoring: false, opening: false },
        Turn { class: Interactive, vt: 0.0, prefill: None, restoring: false, opening: false },
        Turn { class: Interactive, vt: 1.0, prefill: None, restoring: false, opening: true },
    ];
    assert_eq!(x.next(&t[..2]), Some(0));
    assert_eq!(x.next(&t), Some(1));
    // The 4096-token prefix can be a host hit. Its length before open_turn
    // tells us nothing about the size of the eventual prefill.
    t[0].restoring = true;
    assert_eq!(x.next(&t), Some(0));
    t[0].restoring = false;
    t[1].prefill = Some((64, Duration::ZERO));
    assert_eq!(x.next(&t), Some(0));
    t[1].prefill = None;
    t[0].prefill = Some((128, Duration::ZERO));
    assert_eq!(x.next(&t), Some(0));
    t[0].prefill = None;
    assert_eq!(x.next(&t), Some(0));
    t[0].prefill = Some((5000, Duration::ZERO));
    x.vt = [600.0, 0.0];
    assert_eq!(x.next(&t), Some(0));
    // A pending long prefill cannot displace a background decoder whose turn is due.
    x.vt = [50.0, 0.0];
    t[0].vt = 1.0;
    let decoder = Turn { class: Background, vt: 0.0, prefill: None, restoring: false, opening: false };
    let [prefill, old, new] = t;
    assert_eq!(x.next(&[prefill, old, new, decoder]), Some(3));
}

#[test]
fn opening_credit_is_limited_in_worker_time_at_every_share() {
    use super::Class::{Background, Interactive};
    for share in [0.50, 0.65, 0.90] {
        let mut x = Turns { max: 2, share, vt: [8000.0; 2], ids: 0, short: Cell::new(false), at_once: false, pace: 4, last: None, merge: 0, side: 1 };
        let mut t = [
            Turn { class: Interactive, vt: 0.0, prefill: None, restoring: false, opening: true },
            Turn { class: Background, vt: 0.0, prefill: Some((4096, Duration::ZERO)), restoring: false, opening: false },
        ];
        // The first 380 ms include prefill service. Only the request's own
        // virtual time discounts that work, never the class lead.
        t[0].vt += x.charge(Interactive, true, 42.0);
        t[0].vt += x.charge(Interactive, false, 338.0);
        assert_eq!(x.next(&t), Some(0));
        t[0].opening = false;
        assert_eq!(x.next(&t), Some(1));
        t[0].opening = true;
        t[0].vt += x.charge(Interactive, false, 8.0);
        assert_eq!(x.next(&t), Some(1));
    }
}
