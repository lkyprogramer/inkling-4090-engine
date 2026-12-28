// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The exact distribution a judged position leaves, measured on the judges themselves: no seeds, no frequencies.

use super::{judge, judge_at, judge_drawn, judge_drawn_at, judge_targets, pick, share_rows, unit, Draw, Round, SampleScratch, Sampling, Stats, ACCEPT_SALT};

/// A tiny row: a distribution over the tokens 0 and 1 in sixteenths.
fn two(a: u32) -> Vec<(u32, f64)> {
    vec![(0, f64::from(a) / 16.0), (1, f64::from(16 - a) / 16.0)]
}

/// The largest u below 1 in the steps of [`unit`].
const TOP: f64 = 1.0 - 1.0 / (1u64 << 53) as f64;

/// The lengths of the runs over which the step function `f` of a uniform is constant (each value comes in one run).
fn runs<T: PartialEq + Copy>(f: impl Fn(f64) -> T) -> Vec<(T, f64)> {
    let mut out = Vec::new();
    let mut from = 0.0;
    loop {
        let x = f(from);
        if f(TOP) == x {
            out.push((x, 1.0 - from));
            return out;
        }
        // The run ends in (lo, hi].
        let (mut lo, mut hi) = (from, TOP);
        while hi - lo > 1e-16 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if f(mid) == x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        out.push((x, hi - from));
        from = hi;
    }
}

/// How a position's draft comes about.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Root {
    /// Drawn from q ([`judge_drawn`]).
    Drawn,
    /// q's best token ([`judge`]).
    Best,
    /// None: the target's row alone.
    Bare,
}

/// The chance of each token at a position with target `p` and draft distribution `q`, when a draft `d` is verified only if `gate(d)`
/// (else the token is the target's own draw).
fn outcome(p: &[(u32, f64)], q: &[(u32, f64)], root: Root, gate: impl Fn(u32) -> bool) -> Vec<f64> {
    let mut out = vec![0.0; p.len()];
    let bare = |out: &mut Vec<f64>, part: f64| runs(|u| pick(p, u)).iter().for_each(|&(t, m)| out[t as usize] += part * m);
    let best = q.iter().copied().reduce(|a, b| if b.1 > a.1 { b } else { a }).expect("a token").0;
    let drafts = match root {
        Root::Drawn => runs(|u| pick(q, u)),
        Root::Best => vec![(best, 1.0)],
        Root::Bare => return (bare(&mut out, 1.0), out).1,
    };
    for (d, part) in drafts {
        if !gate(d) {
            bare(&mut out, part);
            continue;
        }
        let at = |take: f64, draw: f64| match root {
            Root::Drawn => judge_drawn_at(p, 1.0, d, q, take, draw),
            _ => judge_at(p, 1.0, d, take, draw),
        };
        for (held, m) in runs(|u| at(u, 0.0).is_none()) {
            if held {
                out[d as usize] += part * m;
                continue;
            }
            // `take` only decides whether the draft holds: TOP refuses here.
            for (t, n) in runs(|u| at(TOP, u)) {
                out[t.expect("refused") as usize] += part * m * n;
            }
        }
    }
    out
}

fn off(got: &[f64], p: &[(u32, f64)]) -> f64 {
    assert!(got.iter().all(|x| x.is_finite() && *x >= 0.0), "{got:?}");
    got.iter().zip(p).map(|(g, p)| (g - p.1).abs()).fold((got.iter().sum::<f64>() - 1.0).abs(), f64::max)
}

#[test]
fn a_gate_on_the_drawn_token_biases_and_the_measure_sees_it() {
    // The negative control: verify only when the token that was drawn is likely enough (then: unlikely enough).
    let (p, q) = (two(8), two(14));
    let of = |d: u32| q[d as usize].1;
    let likely = outcome(&p, &q, Root::Drawn, |d| of(d) >= 0.5);
    let unlikely = outcome(&p, &q, Root::Drawn, |d| of(d) < 0.5);
    assert!((likely[0] - 9.0 / 16.0).abs() < 1e-12 && (likely[1] - 7.0 / 16.0).abs() < 1e-12, "{likely:?}");
    assert!((unlikely[0] - 7.0 / 16.0).abs() < 1e-12 && (unlikely[1] - 9.0 / 16.0).abs() < 1e-12, "{unlikely:?}");
}

#[test]
fn a_gate_on_the_best_candidate_leaves_the_target() {
    // The engine's cut (the floor and [`share_rows`]) sees the chance of the best candidate, which no draw changes: 15 x 15 x 4 cases for
    // each of the three roots. The drawn token's own chance as the gate would miss the target in most of them.
    let (mut worst, mut cases, mut biased) = (0f64, 0, 0);
    for (a, b) in (1..16).flat_map(|a| (1..16).map(move |b| (a, b))) {
        let (p, q) = (two(a), two(b));
        let top = q[0].1.max(q[1].1);
        for floor in [0.0, 0.5, 0.9, 1.1] {
            for root in [Root::Drawn, Root::Best, Root::Bare] {
                worst = worst.max(off(&outcome(&p, &q, root, |_| top >= floor), &p));
                cases += 1;
            }
            biased += usize::from(off(&outcome(&p, &q, Root::Drawn, |d| q[d as usize].1 >= floor), &p) > 1e-3);
        }
    }
    assert_eq!(cases, 2700);
    assert!(worst < 1e-12, "off by {worst:e}");
    assert!(biased > 200, "only {biased} of 900 biased by the wrong gate");
}

#[test]
fn edges_of_the_two_rows_leave_the_target() {
    // Three tokens: masses of zero on either side, drafts outside the target, ties, a filtered target of one token.
    let rows = |v: &[[f64; 3]]| v.iter().map(|r| r.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect::<Vec<_>>()).collect::<Vec<_>>();
    let some = rows(&[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.25, 0.5, 0.25], [0.5, 0.25, 0.25], [0.125, 0.0, 0.875]]);
    for p in &some {
        for q in &some {
            for root in [Root::Drawn, Root::Best] {
                // A draw never proposes a token of mass 0, nor may the outcome.
                let got = outcome(p, q, root, |_| true);
                assert!(off(&got, p) < 1e-12, "{root:?} p {p:?} q {q:?}: {got:?}");
            }
        }
        // The target's row holds only the tokens that a filter left.
        let kept: Vec<_> = p.iter().copied().filter(|x| x.1 > 0.0).collect();
        for d in 0..3 {
            for u in [0.0, 0.5, TOP] {
                let t = judge_at(&kept, 1.0, d, u, u).unwrap_or(d);
                assert!(kept.iter().any(|x| x.0 == t), "draft {d}: {t} is not a target token");
            }
        }
    }
}

#[test]
fn a_round_judges_each_position_with_its_own_uniforms() {
    // Depths 2 to 4: the round's outcome is the judges' one after the other, each at its own position, up to the first refusal or the limit.
    let sp0 = Sampling { temp: 1.0, top_p: 1.0, top_k: 0, seed: 0 };
    let logits = |p: &[(u32, f64)]| p.iter().map(|x| x.1.ln() as f32).collect::<Vec<f32>>();
    let (mut st, mut scratch) = (Stats::default(), SampleScratch::default());
    let mut ends = [0usize; 6];
    for seed in 0..4000u64 {
        let sp = Sampling { seed, ..sp0 };
        let (depth, c0) = (2 + (seed % 3) as usize, seed * 7);
        let q: Vec<_> = (0..depth).map(|k| two(1 + ((seed + 5 * k as u64) % 15) as u32)).collect();
        let draw: Draw = sp.draw(1.0, c0);
        let mut step = vec![0];
        step.extend(q.iter().zip(draw.u).map(|(q, u)| pick(q, f64::from(u))));
        let rows: Vec<Vec<f32>> = (0..=depth).map(|k| logits(&two(1 + ((3 * seed + k as u64) % 15) as u32))).collect();
        for limit in [depth + 1, 1 + (seed % depth as u64) as usize] {
            let drawn = seed % 2 == 0;
            let round = Round { step: &step, dist: if drawn { &q } else { &[] }, c0, limit };
            let got = judge_targets(&mut st, &sp, None, |i| Ok(rows[i].clone()), &round, &mut scratch).unwrap().unwrap();
            let want = (0..=depth)
                .find_map(|i| {
                    let pos = c0 + i as u64 + 1;
                    let (w, mass) = sp.dist(super::host_cands(&rows[i], sp.span()));
                    let Some(&d) = step.get(i + 1).filter(|_| i < limit) else {
                        return Some(if i == limit { (i, step[i]) } else { (i, pick(&w, unit(seed, pos) * mass)) });
                    };
                    let kept = if drawn { judge_drawn(&w, mass, d, &q[i], seed, pos) } else { judge(&w, mass, d, seed, pos) };
                    let (take, draw) = (unit(seed ^ ACCEPT_SALT, pos), unit(seed, pos));
                    assert_eq!(kept, if drawn { judge_drawn_at(&w, mass, d, &q[i], take, draw) } else { judge_at(&w, mass, d, take, draw) });
                    kept.map(|t| (i, t))
                })
                .expect("an end");
            assert_eq!(got, want, "seed {seed} limit {limit}");
            ends[got.0] += 1;
        }
    }
    assert!(ends[..=4].iter().all(|&n| n > 50), "{ends:?}");
}

#[test]
fn a_row_is_shared_out_before_its_own_draw() {
    // The k-th draft of a request goes into the verify by its first k chances alone. The k-th chance is the best candidate's after the
    // drafts before it, so neither its own draw nor a later one can move it in or out.
    let steps = [1.0f32, 0.9, 0.6, 0.3];
    let lists: Vec<Vec<f32>> = (0..64)
        .map(|n| {
            let mut p = 1.0;
            (0..3).map(|k| (p *= steps[n >> (2 * k) & 3], p).1).collect()
        })
        .collect();
    let mut cut = 0;
    for (rows, class) in (2..=8).flat_map(|r| [(true, true), (true, false), (false, true)].map(|c| (r, c))) {
        for (x, a) in lists.iter().enumerate() {
            for b in lists.iter().step_by(5) {
                let taken = |a: &[f32]| share_rows(rows, &[(class.0, a), (class.1, b)])[0];
                let n = taken(a);
                cut += usize::from(n < a.len());
                for k in 0..a.len() {
                    // Every list with the same first k + 1 chances.
                    for other in lists.iter().enumerate().filter(|(y, _)| (x ^ y) & ((1 << (2 * (k + 1))) - 1) == 0).map(|(_, o)| o) {
                        assert_eq!(taken(other) > k, n > k, "draft {k} of {a:?} and {other:?} beside {b:?} in {rows} rows");
                    }
                }
            }
        }
    }
    assert!(cut > 1000, "{cut}");
}

#[test]
fn equal_seeds_at_equal_positions_are_one_draw() {
    // The limit of the argument above: two requests of one seed draw their drafts at the same position with the same uniform. The third chance
    // of B (positions 10, 11, 12) depends on its draw at 11, so whether A's draft at 11 is verified then depends on A's own draw. Different
    // seeds (the default: one per request) have no such link.
    let sp = |seed| Sampling { temp: 1.0, top_p: 1.0, top_k: 0, seed };
    let (a, b) = (sp(5).draw(1.0, 10), sp(5).draw(1.0, 9));
    assert_eq!((a.u[0], a.u[1]), (b.u[1], b.u[2]));
    assert_ne!(a.u[0], sp(6).draw(1.0, 9).u[1]);
    let (p, q) = (two(8), two(14));
    // B's draft at 11 comes from the same q: after token 0 its next chance is high, after token 1 low. Five rows: two anchors, three drafts.
    let taken = |d: u32| {
        let last = if d == 0 { 0.8 } else { 0.1 };
        share_rows(5, &[(true, &[0.5]), (true, &[0.9, 0.85, last])])[0] > 0
    };
    assert_eq!((taken(0), taken(1)), (false, true));
    let got = outcome(&p, &q, Root::Drawn, taken);
    assert!((got[0] - 7.0 / 16.0).abs() < 1e-12, "{got:?}");
}
