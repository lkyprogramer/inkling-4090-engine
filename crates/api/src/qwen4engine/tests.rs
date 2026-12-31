// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD

use super::residency::{first_out, first_to_go, longest_prefix, oldest, PARK_STALE};
use super::{
    block_rows, emit, emit_round, host_cands, host_cands_into, judge, judge_drawn, judge_targets, log_round, pick, prepare_lookup, round_log_json, share_rows, spaced, target_limit, unit, Class,
    Lookup, LookupBuilder, LookupHandle, Prefill, PrefillRun, PrefixCache, Round, SampleScratch, Sampling, Stats, Turn, Turns, ACCEPT_SALT, LOOKUP_BG_THRESHOLD, SAMPLE_CAP,
};
use crate::engine::{self, Event, Job};
use std::cell::Cell;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

#[test]
fn a_prompt_starts_from_the_longest_shared_prefix_it_extends() {
    // Q4-26: only prefixes shorter than the prompt that it starts with; the longest of them.
    let p: [&[u32]; 4] = [&[1, 2], &[1, 2, 3], &[1, 9], &[1, 2, 3, 4]];
    assert_eq!(longest_prefix(p.iter().copied().enumerate(), &[1, 2, 3, 5]), Some((3, 1)));
    assert_eq!(longest_prefix(p.iter().copied().enumerate(), &[1, 2, 3, 4]), Some((3, 1)));
    assert_eq!(longest_prefix(p.iter().copied().enumerate(), &[1, 2, 3, 4, 0]), Some((4, 3)));
    assert_eq!(longest_prefix(p.iter().copied().enumerate(), &[7, 1, 2]), None);
    assert_eq!(longest_prefix([(0, &[][..])].into_iter(), &[1]), None);
    let t = std::time::Instant::now();
    let later = t + std::time::Duration::from_secs(1);
    assert_eq!(oldest([later, t, later].into_iter().enumerate()), Some(1));
    assert_eq!(oldest(std::iter::empty::<(usize, Instant)>()), None);
}

#[test]
fn a_prefix_is_stored_at_the_first_of_two_ends_close_together() {
    let at = |ends: &[usize], min| spaced(ends.iter().copied(), min);
    // pi: the tools, then a system message with the working directory; Codex: both ends far apart.
    assert_eq!(at(&[1516, 1659], 1024), [1516]);
    assert_eq!(at(&[4047, 8028], 1024), [4047, 8028]);
    // Few tools: the first end alone is too short, the second is not.
    assert_eq!(at(&[612, 1106], 1024), [1106]);
    assert_eq!(at(&[1024, 2048], 1024), [1024, 2048]);
    assert_eq!(at(&[1023, 2046], 1024), [2046]);
    assert!(at(&[500, 900], 1024).is_empty() && at(&[], 1024).is_empty());
}

#[test]
fn interactive_requests_get_their_share_of_the_turns() {
    // KV-2: one interactive decode beside three background ones, rounds of 8 ms: it gets 65% of the time, they a third of the
    // rest each; alone in its class, a class takes everything and saves up nothing meanwhile.
    let run = |n: usize, class: &[Class], prefill: Option<usize>, x: &mut Turns| {
        let mut used = vec![0.0; class.len()];
        let mut vt = vec![0.0; class.len()];
        for _ in 0..n {
            let t: Vec<Turn> = class.iter().zip(&vt).enumerate().map(|(i, (&class, &vt))| Turn { class, vt, prefill: (prefill == Some(i)).then_some((100_000, Duration::ZERO)) }).collect();
            let i = x.next(&t).unwrap();
            let ms = if prefill == Some(i) { 330.0 } else { 8.0 };
            vt[i] += x.charge(class[i], prefill == Some(i), ms);
            used[i] += ms;
        }
        let sum: f64 = used.iter().sum();
        used.into_iter().map(|u| u / sum).collect::<Vec<_>>()
    };
    let (it, bg) = (Class::Interactive, Class::Background);
    let new = || Turns { max: 4, share: 0.65, vt: [0.0; 2], ids: 0, short: Cell::new(false), at_once: false, pace: 4, last: None, merge: 0, side: 2 };
    let u = run(4000, &[bg, it, bg, bg], None, &mut new());
    assert!((u[1] - 0.65).abs() < 0.01 && [0, 2, 3].iter().all(|&i: &usize| (u[i] - 0.35 / 3.0).abs() < 0.01), "{u:?}");
    // A background prefill does not take the interactive decode's share.
    let u = run(4000, &[it, bg], Some(1), &mut new());
    assert!((u[0] - 0.65).abs() < 0.02, "{u:?}");
    // Within a class a prefill gets two thirds beside a decode.
    let u = run(4000, &[it, it], Some(0), &mut new());
    assert!((u[0] - 2.0 / 3.0).abs() < 0.02, "{u:?}");
    // After background work alone, a new interactive request does not make up for time it did not wait.
    let mut x = new();
    run(1000, &[bg], None, &mut x);
    let u = run(1000, &[bg, it], None, &mut x);
    assert!((u[1] - 0.65).abs() < 0.02, "{u:?}");
    assert!(new().next(&[]).is_none());
}

#[test]
fn a_first_token_is_not_followed_by_the_next_prefill() {
    // Requests with long prompts that come together: 30 launches of 315 ms each, then 200 rounds of 8 ms. Once one decodes, it waits out one
    // launch of the others at a time, not the whole of their prefills.
    for n in [2, 3, 4] {
        let mut x = Turns { max: 4, share: 0.65, vt: [0.0; 2], ids: 0, short: Cell::new(false), at_once: false, pace: 4, last: None, merge: 0, side: 2 };
        let (mut launches, mut rounds, mut vt) = (vec![30usize; n], vec![200usize; n], vec![0.0; n]);
        let (mut now, mut ran, mut longest) = (0.0, vec![0.0; n], 0.0f64);
        loop {
            let ids: Vec<usize> = (0..n).filter(|&i| rounds[i] > 0).collect();
            let t: Vec<Turn> = ids.iter().map(|&i| Turn { class: Class::Interactive, vt: vt[i], prefill: (launches[i] > 0).then_some((launches[i] * 4096, Duration::ZERO)) }).collect();
            let Some(k) = x.next(&t) else { break };
            let (i, prefill) = (ids[k], launches[ids[k]] > 0);
            let ms = if prefill { 315.0 } else { 8.0 };
            now += ms;
            if prefill {
                launches[i] -= 1;
            } else {
                rounds[i] -= 1;
                longest = longest.max(now - ran[i]);
            }
            ran[i] = now;
            let part = x.charge(Class::Interactive, prefill, ms);
            Turns::billed(&t, k).for_each(|k| vt[ids[k]] += part);
        }
        assert!(longest < 400.0, "{n} requests: {longest} ms");
        assert!(launches.iter().chain(&rounds).all(|&l| l == 0));
    }
}

#[test]
fn background_conversations_leave_the_pool_first() {
    // KV-1: (index, last use, background) at request 100: background ones first, oldest first; an interactive one unused for
    // more than PARK_STALE requests counts as background; the interactive ones last.
    assert_eq!(first_out(100, [(0, 90, false), (1, 99, true), (2, 95, true)].into_iter()), Some(2));
    assert_eq!(first_out(100, [(0, 90, false), (1, 95, false)].into_iter()), Some(0));
    assert_eq!(first_out(100, [(0, 100 - PARK_STALE - 1, false), (1, 95, true), (2, 60, false)].into_iter()), Some(0));
    assert_eq!(first_out(100, std::iter::empty::<(usize, u64, bool)>()), None);
}

#[test]
fn the_stale_then_the_shortest_lane_goes_first() {
    // Q4-23 / Q4-24 (index, last use, held tokens): at clock 100, lane 2 is stale (unused for more than PARK_STALE requests)
    // and goes first though it is the longest; without a stale lane, the shortest goes.
    let c = 100;
    let stale = c - PARK_STALE - 1;
    assert_eq!(first_to_go(c, [(0, 99, 20_000), (1, 98, 9_000), (2, stale, 190_000)].into_iter()), Some(2));
    assert_eq!(first_to_go(c, [(0, 99, 20_000), (1, 98, 9_000), (2, 97, 190_000)].into_iter()), Some(1));
    assert_eq!(first_to_go(c, std::iter::empty::<(usize, u64, usize)>()), None);
}

#[test]
fn round_log_is_kept_only_when_recorded() {
    // v3.0.453 (ASTRAL_REQUEST_LOG_ROUNDS): without the switch a round leaves no record; with it, one
    // [c0, drafts, accepted, kept, propose_us, verify_us, lookup] array per round, in order. v3.0.455: lookup rounds are
    // counted either way.
    let t = std::time::Instant::now();
    let mut off = Stats::default();
    log_round(&mut off, 10, vec![1, 2], 1, 1, true, Some(t), Some(t));
    assert!(off.round_log.is_none());
    assert_eq!((off.lookups, off.lookup_accepted), (1, 1));
    let mut on = Stats { round_log: Some(Vec::new()), ..Stats::default() };
    log_round(&mut on, 10, vec![1, 2, 3], 2, 2, false, Some(t), Some(t));
    log_round(&mut on, 13, vec![4], 0, 0, true, Some(t), Some(t));
    let v = round_log_json(on.round_log.as_deref().unwrap());
    assert_eq!(v.as_array().map(Vec::len), Some(2));
    assert_eq!(v[0][0], 10);
    assert_eq!(v[0][1], serde_json::json!([1, 2, 3]));
    assert_eq!((v[0][2].as_u64(), v[0][3].as_u64()), (Some(2), Some(2)));
    assert_eq!((v[1][0].as_u64(), v[1][2].as_u64()), (Some(13), Some(0)));
    assert!(v[1][4].is_u64() && v[1][5].is_u64());
    assert_eq!((v[0][6].as_u64(), v[1][6].as_u64()), (Some(0), Some(1)));
    assert_eq!((on.lookups, on.lookup_accepted), (1, 0));
}

#[test]
fn lookup_proposes_what_followed_the_latest_earlier_occurrence() {
    // v3.0.455 (ASTRAL_Q4_LOOKUP): the last n tokens [1, 2, 3] occur at 0 and 4; the later one proposes what followed it, up
    // to the anchor.
    let mut l = Lookup::new(3, 1, 7, &[1, 2, 3, 4, 1, 2, 3, 5, 1, 2], 64);
    assert_eq!(l.propose(&[3]), Some(vec![5, 1, 2, 3]));
    // At most cap tokens, and the anchor's own n-gram is never its own match.
    let mut l = Lookup::new(2, 1, 3, &[9, 7, 8, 1, 2, 3, 4, 5, 6, 7], 64);
    assert_eq!(l.propose(&[8]), Some(vec![1, 2, 3]));
    let mut l = Lookup::new(3, 1, 7, &[1, 2, 3], 64);
    assert_eq!(l.propose(&[]), None);
    // A run of one token: the n-gram ending just before the anchor proposes one token.
    let mut l = Lookup::new(2, 1, 7, &[0, 7, 7, 7], 64);
    assert_eq!(l.propose(&[7]), Some(vec![7]));
}

#[test]
fn lookup_follows_the_tokens_sent_and_its_minimum() {
    // The output joins the sequence as it is sent; a proposal shorter than min is none.
    let prompt = [5, 6, 1, 2, 3, 4];
    let mut l = Lookup::new(2, 1, 7, &prompt, 64);
    assert_eq!(l.propose(&[9]), None);
    assert_eq!(l.propose(&[9, 1, 2]), Some(vec![3, 4, 9, 1, 2]));
    assert_eq!(l.propose(&[9, 1, 2, 3, 4, 9]), Some(vec![1, 2, 3, 4, 9]));
    let mut l = Lookup::new(2, 4, 7, &prompt, 64);
    assert_eq!(l.propose(&[1, 2, 3, 5, 6]), Some(vec![1, 2, 3, 4, 1, 2, 3]));
    assert_eq!(l.propose(&[1, 2, 3, 5, 6, 7, 8, 7, 8]), None);
}

#[test]
fn lookup_table_stays_half_empty() {
    // Dynamic power-of-two growth keeps at most half the slots used without dropping n-grams.
    let prompt: Vec<u32> = (0..4000).collect();
    let mut l = Lookup::new(2, 1, 7, &prompt, 10);
    assert_eq!(l.keys.len(), 8192);
    assert_eq!(l.propose(&[4001]), None);
    assert_eq!(l.used, 3999);
    assert!(2 * l.used <= l.keys.len());
    let mut l = Lookup::new(2, 1, 7, &[], 10);
    assert_eq!(l.keys.len(), 1024);
    let out: Vec<u32> = (0..2000).collect();
    assert_eq!(l.propose(&out), None);
    assert_eq!(l.used, 1998);
    assert_eq!(l.keys.len(), 4096);
    assert!(2 * l.used <= l.keys.len());
    let mut more = out.clone();
    more.extend([0, 1]);
    assert_eq!(l.propose(&more), Some(vec![2, 3, 4, 5, 6, 7, 8]));
    // Late n-grams inserted after rehashing are retained too.
    more.extend([1500, 1501]);
    assert_eq!(l.propose(&more), Some(vec![1502, 1503, 1504, 1505, 1506, 1507, 1508]));
}

#[test]
fn lookup_short_prompt_with_full_capacity_limit_does_not_preallocate_full_table() {
    // Regression test: a 100-token prompt with limit = 262,144 must allocate at most 4,096 slots
    // (1,024 slots with u32 vals = 12 KiB) instead of full-capacity 524,288 slots (8 MiB).
    let prompt: Vec<u32> = (0..100).collect();
    let l = Lookup::new(8, 1, 7, &prompt, 262_144);
    assert!(l.keys.len() <= 4_096, "allocated {} slots for 100-token prompt", l.keys.len());
    assert_eq!(l.keys.len(), 1_024);
    assert_eq!(l.vals.len(), l.keys.len());
    let table_bytes = l.keys.len() * std::mem::size_of::<u64>() + l.vals.len() * std::mem::size_of::<u32>();
    assert!(table_bytes <= 32 * 1024, "table allocated {table_bytes} bytes");
}

/// Baseline synchronous Lookup with full-capacity preallocation for exact behavioral parity checks.
struct BaselineLookup {
    n: usize,
    min: usize,
    cap: usize,
    p0: usize,
    seq: Vec<u32>,
    keys: Vec<u64>,
    vals: Vec<usize>,
    used: usize,
    built: usize,
}

impl BaselineLookup {
    fn new(n: usize, min: usize, cap: usize, prompt: &[u32], limit: usize) -> Self {
        let slots = (2 * limit.max(prompt.len())).next_power_of_two().max(1024);
        Self { n, min, cap, p0: prompt.len(), seq: prompt.to_vec(), keys: vec![0; slots], vals: vec![0; slots], used: 0, built: 0 }
    }

    fn hash(g: &[u32]) -> u64 {
        let mut h = 0x243F_6A88_85A3_08D3u64;
        for &t in g {
            h = (h ^ u64::from(t)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        }
        h ^= h >> 32;
        h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        (h ^ (h >> 32)) | 1
    }

    fn insert(&mut self, at: usize) {
        let h = Self::hash(&self.seq[at..at + self.n]);
        let mask = self.keys.len() - 1;
        let mut i = (h as usize) & mask;
        loop {
            if self.keys[i] == h {
                self.vals[i] = at;
                return;
            }
            if self.keys[i] == 0 {
                if 2 * (self.used + 1) <= self.keys.len() {
                    (self.keys[i], self.vals[i]) = (h, at);
                    self.used += 1;
                }
                return;
            }
            i = (i + 1) & mask;
        }
    }

    fn find(&self, h: u64) -> Option<usize> {
        let mask = self.keys.len() - 1;
        let mut i = (h as usize) & mask;
        loop {
            match self.keys[i] {
                0 => return None,
                k if k == h => return Some(self.vals[i]),
                _ => i = (i + 1) & mask,
            }
        }
    }

    fn propose(&mut self, out: &[u32]) -> Option<Vec<u32>> {
        if let Some(new) = out.get(self.seq.len() - self.p0..) {
            self.seq.extend_from_slice(new);
        }
        let (n, end) = (self.n, self.seq.len());
        if end <= n {
            return None;
        }
        while self.built + n < end {
            self.insert(self.built);
            self.built += 1;
        }
        let tail = &self.seq[end - n..];
        let at = self.find(Self::hash(tail)).filter(|&p| self.seq[p..p + n] == *tail)?;
        let (from, to) = (at + n, (at + n + self.cap).min(end));
        (to - from >= self.min).then(|| self.seq[from..to].to_vec())
    }
}

#[test]
fn lookup_dynamic_growth_reuse_rewind_and_bg_build_match_baseline() {
    let builder = LookupBuilder::new();
    let cancel = Arc::new(AtomicBool::new(false));
    let (n, min, cap, limit) = (4, 1, 7, 65_536);

    let check_rounds = |got: &mut Lookup, prompt: &[u32], steps: &[Vec<u32>]| {
        let mut base = BaselineLookup::new(n, min, cap, prompt, limit);
        let mut out = Vec::new();
        for chunk in steps {
            out.extend_from_slice(chunk);
            assert_eq!(got.propose(&out), base.propose(&out));
        }
    };

    // 1. Short prompt with output long enough to trigger multiple rehashes (1024 -> 2048 -> 4096).
    let short_prompt: Vec<u32> = (0..100).map(|i| (i * 13) % 500).collect();
    let handle = prepare_lookup(Some(&builder), None, None, n, min, cap, &short_prompt, limit, &cancel);
    assert!(matches!(handle, LookupHandle::Ready(_)));
    let mut lk = handle.into_lookup().unwrap();
    assert_eq!(lk.keys.len(), 1024);
    let mut rehash_steps = Vec::new();
    for i in 0..1600u32 {
        // Periodically repeat earlier n-grams so both hits and misses are verified across rehashes.
        if i % 200 == 150 {
            rehash_steps.push(short_prompt[10..14].to_vec());
        } else {
            rehash_steps.push(vec![10_000 + i]);
        }
    }
    check_rounds(&mut lk, &short_prompt, &rehash_steps);
    assert!(lk.keys.len() >= 4096, "expected dynamic growth, got {}", lk.keys.len());

    // 2. Cold long prompt (> LOOKUP_BG_THRESHOLD) offloaded to background CPU worker.
    let mut cold_prompt: Vec<u32> = (0..(LOOKUP_BG_THRESHOLD + 2000) as u32).map(|i| (i.wrapping_mul(31) ^ (i >> 3)) % 20_000).collect();
    // Plant a known recurring pattern in the prompt.
    let motif = [42_001u32, 42_002, 42_003, 42_004, 42_005, 42_006, 42_007, 42_008, 42_009];
    cold_prompt[500..509].copy_from_slice(&motif);
    cold_prompt[5000..5009].copy_from_slice(&[42_001, 42_002, 42_003, 42_004, 99_001, 99_002, 99_003, 99_004, 99_005]);
    let handle = prepare_lookup(Some(&builder), None, Some(0), n, min, cap, &cold_prompt, limit, &cancel);
    assert!(matches!(handle, LookupHandle::Pending(_)));
    let mut turn1_lk = handle.into_lookup().unwrap();
    let turn1_steps = vec![vec![42_001, 42_002, 42_003, 42_004], vec![99_001, 99_002], vec![77_001, 77_002, 77_003, 77_004]];
    check_rounds(&mut turn1_lk, &cold_prompt, &turn1_steps);

    // 3. Multi-turn continuation (small suffix <= LOOKUP_BG_THRESHOLD): reuses turn1_lk synchronously via verified reused length.
    let mut turn2_prompt = cold_prompt.clone();
    for step in &turn1_steps {
        turn2_prompt.extend_from_slice(step);
    }
    let turn2_reused = turn2_prompt.len();
    turn2_prompt.extend((0..300u32).map(|i| 60_000 + i));
    let handle = prepare_lookup(Some(&builder), Some(turn1_lk), Some(turn2_reused), n, min, cap, &turn2_prompt, limit, &cancel);
    assert!(matches!(handle, LookupHandle::Ready(_)));
    let mut turn2_lk = handle.into_lookup().unwrap();
    let turn2_steps = vec![vec![60_010, 60_011, 60_012, 60_013], vec![42_001, 42_002, 42_003, 42_004], vec![77_001, 77_002, 77_003, 77_004]];
    check_rounds(&mut turn2_lk, &turn2_prompt, &turn2_steps);

    // 4. Multi-turn continuation (large suffix > LOOKUP_BG_THRESHOLD): reuses turn2_lk via background extend.
    let mut turn3_prompt = turn2_prompt.clone();
    for step in &turn2_steps {
        turn3_prompt.extend_from_slice(step);
    }
    let turn3_reused = turn3_prompt.len();
    turn3_prompt.extend((0..(LOOKUP_BG_THRESHOLD + 500) as u32).map(|i| 80_000 + i));
    let handle = prepare_lookup(Some(&builder), Some(turn2_lk), Some(turn3_reused), n, min, cap, &turn3_prompt, limit, &cancel);
    assert!(matches!(handle, LookupHandle::Pending(_)));
    let mut turn3_lk = handle.into_lookup().unwrap();
    let turn3_steps = vec![vec![80_100, 80_101, 80_102, 80_103], vec![42_001, 42_002, 42_003, 42_004]];
    check_rounds(&mut turn3_lk, &turn3_prompt, &turn3_steps);

    // 5. Rewind to an earlier prefix: stale positions past the rewound prompt must never be served.
    let rewound_prompt = cold_prompt[..1_000].to_vec();
    let handle = prepare_lookup(Some(&builder), Some(turn3_lk), Some(1_000), n, min, cap, &rewound_prompt, limit, &cancel);
    assert!(matches!(handle, LookupHandle::Ready(_)));
    let mut rewound_lk = handle.into_lookup().unwrap();
    // [42_001..42_004] now only occurs at 500 (followed by rewound_prompt[504..511]), NOT at 5000 (followed by 99_001..).
    let rewind_steps = vec![vec![42_001, 42_002, 42_003, 42_004], vec![80_100, 80_101, 80_102, 80_103]];
    assert_eq!(rewound_lk.propose(&[42_001, 42_002, 42_003, 42_004]), Some(rewound_prompt[504..511].to_vec()));
    let mut rewound_lk2 = prepare_lookup(Some(&builder), None, None, n, min, cap, &rewound_prompt, limit, &cancel).into_lookup().unwrap();
    check_rounds(&mut rewound_lk2, &rewound_prompt, &rewind_steps);

    // 6. Mid-prefix divergence (same length, edited token): must discard stale table and rebuild cleanly.
    let mut diverged = rewound_prompt.clone();
    diverged[505] = 55_555;
    let handle = prepare_lookup(Some(&builder), Some(rewound_lk), None, n, min, cap, &diverged, limit, &cancel);
    let mut diverged_lk = handle.into_lookup().unwrap();
    check_rounds(&mut diverged_lk, &diverged, &rewind_steps);
}

#[test]
fn lookup_background_build_stops_promptly_on_cancel_or_drop() {
    let builder = LookupBuilder::new();
    let prompt: Vec<u32> = (0..50_000).collect();

    // Dropping PendingLookup without waiting sets its internal cancel flag and does not block.
    let cancel1 = Arc::new(AtomicBool::new(false));
    let handle1 = prepare_lookup(Some(&builder), None, None, 8, 1, 7, &prompt, 262_144, &cancel1);
    assert!(matches!(handle1, LookupHandle::Pending(_)));
    drop(handle1);

    // Pre-cancelled job_cancel causes background worker to abort and return None.
    let cancel2 = Arc::new(AtomicBool::new(true));
    let handle2 = prepare_lookup(Some(&builder), None, None, 8, 1, 7, &prompt, 262_144, &cancel2);
    assert!(handle2.into_lookup().is_none());

    // Subsequent normal job still completes cleanly on the same worker.
    let cancel3 = Arc::new(AtomicBool::new(false));
    let mut lk = prepare_lookup(Some(&builder), None, None, 4, 1, 7, &prompt, 262_144, &cancel3).into_lookup().unwrap();
    assert_eq!(lk.propose(&[100, 101, 102, 103]), Some(vec![104, 105, 106, 107, 108, 109, 110]));
}

#[test]
fn end_point_is_the_last_launch_boundary_before_the_ask() {
    // Q4-21 (ASTRAL_Q4_REUSE_END): launch boundaries are start + k * tmax; the end point is the last one at least `end`
    // tokens before the prompt's end, and none when that is not past the start.
    use astral_model::qwen4::session::PrefixCache;
    let pc = PrefixCache::with_marks(8192, 4096).with_end(256);
    assert_eq!(pc.end_point(0, 194_815), Some(192_512));
    assert_eq!(pc.end_point(0, 22_796), Some(20_480));
    assert_eq!(pc.end_point(0, 192_600), Some(188_416));
    assert_eq!(pc.end_point(16_384, 23_044), Some(20_480));
    assert_eq!(pc.end_point(0, 4_000), None);
    assert_eq!(pc.end_point(0, 4_352), Some(4_096));
    assert_eq!(pc.end_point(0, 4_351), None);
    assert_eq!(pc.end_point(194_815, 195_200), None);
    assert_eq!(pc.end_point(0, 100), None);
    assert_eq!(PrefixCache::with_marks(8192, 4096).end_point(0, 194_815), None);
    assert_eq!(PrefixCache::with_marks(0, 4096).with_end(256).end_point(0, 194_815), None);
    // ASTRAL_Q4_REUSE_END_IN: exactly 256 before the end for a prefill of at least one launch, the aligned rule below it.
    let pi = PrefixCache::with_marks(8192, 4096).with_end(256).with_end_inner(true);
    assert_eq!(pi.end_point(0, 194_815), Some(194_559));
    assert_eq!(pi.end_point(16_384, 23_044), Some(22_788));
    assert_eq!(pi.end_point(194_815, 198_911), Some(198_655));
    assert_eq!(pi.end_point(194_815, 198_910), None);
    assert_eq!(pi.end_point(194_815, 195_200), None);
    assert_eq!(pi.end_point(0, 8_300), None);
    // ASTRAL_Q4_REUSE_END_IN_MIN: below it the aligned rule.
    let pm = PrefixCache::with_marks(8192, 4096).with_end(256).with_end_inner(true).with_end_inner_min(65_536);
    assert_eq!(pm.end_point(0, 194_815), Some(194_559));
    assert_eq!(pm.end_point(0, 22_796), Some(20_480));
    assert_eq!(pm.end_point(16_384, 23_044), Some(20_480));
}

#[test]
fn a_spent_thinking_budget_ends_the_round_at_its_token() {
    // v3.0.465: the model's tokens in the open reasoning count down; the one that spends the budget is sent and not kept (the
    // closing text is computed after it); a close of the model's own ends the count.
    let run = |budget: usize, acc: &[u32], next: u32| {
        let (tx, rx) = mpsc::channel();
        let (class, marks, queued, yields) = Job::sched(crate::engine::Class::Interactive, &[1], 0);
        let think = Some(crate::engine::ThinkBudget { budget, close: 77, tool_open: 80, end: vec![76, 77, 78] });
        let job = Job {
            prompt: vec![1],
            salt: 0,
            max_tokens: 100,
            stop_ids: vec![99],
            use_draft: true,
            sampling: None,
            top_k: 0,
            cancel: Arc::new(AtomicBool::new(false)),
            halt: Arc::default(),
            tx,
            trace: None,
            class,
            marks,
            queued,
            yields,
            anchors: Vec::new(),
            think,
            names: None,
            active: None,
        };
        let mut st = Stats { think_left: Some(budget), ..Stats::default() };
        let limit = target_limit(&job, &st, acc);
        let mut fin = None;
        let kept = emit_round(&job, &mut st, acc, next, &mut fin);
        if fin == Some("budget") && kept < acc.len() {
            assert_eq!(limit, kept + 1);
        }
        drop(job);
        let sent: Vec<u32> = rx.iter().filter_map(|e| if let Event::Token(t) = e { Some(t) } else { None }).collect();
        (kept, fin, sent, st.think_left, st.think_tokens)
    };
    assert_eq!(run(2, &[1, 2, 3], 4), (1, Some("budget"), vec![1, 2], Some(0), 2));
    assert_eq!(run(4, &[1, 2, 3], 4), (3, Some("budget"), vec![1, 2, 3, 4], Some(0), 4));
    assert_eq!(run(9, &[1, 2, 3], 4), (3, None, vec![1, 2, 3, 4], Some(5), 4));
    assert_eq!(run(1, &[80, 2], 3), (2, None, vec![80, 2, 3], None, 0));
    assert_eq!(run(2, &[1], 80), (1, None, vec![1, 80], None, 1));
    assert_eq!(run(2, &[1, 77, 3], 4), (3, None, vec![1, 77, 3, 4], None, 1));
}

/// What the engine sends for the model's tokens `model` (without a device: a completed name is followed by the model's text after
/// its own ending, `>` and a line break); how many names it completed. For the tests of the answer the client gets.
pub(crate) fn send_answer(job: &Job, model: &[u32]) -> usize {
    let (mut st, mut done, mut i) = (Stats::default(), 0, 0);
    while i < model.len() {
        match emit(job, &mut st, model[i]) {
            Some("name") => {
                for x in std::mem::take(&mut st.name_rest) {
                    assert_eq!(emit(job, &mut st, x), None);
                }
                (done, i) = (done + 1, i + 2);
            }
            f => {
                assert_eq!(f, None);
                i += 1;
            }
        }
    }
    done
}

#[test]
fn a_tool_name_ended_early_is_completed_when_only_one_starts_so() {
    // The Codex client's tools: the model wrote "exec" for "exec_command" (3 of 359 requests) and the whole answer was refused.
    let q = crate::qwen4chat::toy();
    let ids = |s: &str| s.bytes().map(u32::from).collect::<Vec<_>>();
    let open = q.c.tool_open;
    // A round per slice of the model's tokens (its last one the row after the accepted drafts); what force_name would send follows.
    let run = |names: &[&str], text: &str, round: usize| {
        let (tx, rx) = mpsc::channel();
        let mut job = Job::new_for_test(vec![1]);
        (job.tx, job.max_tokens, job.names) = (tx, 1000, q.tool_names(names.iter().copied()));
        let (mut st, mut fin) = (Stats::default(), None);
        let model: Vec<u32> = ids("ok").into_iter().chain([open]).chain(ids(text)).collect();
        for r in model.chunks(round) {
            let before = st.tokens.len();
            let kept = emit_round(&job, &mut st, &r[..r.len() - 1], r[r.len() - 1], &mut fin);
            if fin == Some("name") {
                // The state holds exactly what was sent.
                assert_eq!(kept, st.tokens.len() - before);
                break;
            }
            assert_eq!(fin, None);
        }
        let rest = std::mem::take(&mut st.name_rest);
        for &x in &rest {
            assert_eq!(emit(&job, &mut st, x), None);
        }
        assert!(fin.is_none() || st.name_at.is_none());
        drop(job);
        let sent: Vec<u32> = rx.iter().filter_map(|e| if let Event::Token(t) = e { Some(t) } else { None }).collect();
        assert_eq!(sent, st.tokens);
        (fin, String::from_utf8(sent[3..].iter().map(|&t| t as u8).collect()).unwrap())
    };
    let codex = ["exec_command", "write_stdin", "spawn_agent", "send_input", "wait_agent"];
    for round in [1, 2, 3, 7, 40] {
        assert_eq!(run(&codex, "\n<function=exec>\n<parameter=cmd>", round), (Some("name"), "\n<function=exec_command>\n".into()));
        // A right name, one that several start with, one that none starts with, an empty one, and one that only shares a start.
        for text in ["\n<function=exec_command>\n<parameter=cmd>", "\n<function=s>\n", "\n<function=shell>\n", "\n<function=>\n", "\n<function=exec_cmd>\n", "\nplain>\n"] {
            assert_eq!(run(&codex, text, round), (None, text.into()), "{text}");
        }
        // A tool whose name another one goes on with is itself.
        assert_eq!(run(&["exec", "exec_command"], "\n<function=exec>\n", round), (None, "\n<function=exec>\n".into()));
    }
    assert!(q.tool_names([].into_iter()).is_none());
}

#[test]
fn a_halted_request_ends_as_at_a_stop_token() {
    // A stop string found by the client side: nothing more is sent, the round keeps nothing past what was sent, and the end is
    // "stop" even when the client has gone since (the conversation is kept).
    let (tx, rx) = mpsc::channel();
    let mut job = Job::new_for_test(vec![1]);
    (job.tx, job.max_tokens) = (tx, 100);
    let (mut st, mut fin) = (Stats::default(), None);
    assert_eq!((emit_round(&job, &mut st, &[1, 2], 3, &mut fin), fin), (2, None));
    job.halt.store(true, std::sync::atomic::Ordering::Relaxed);
    job.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!((emit_round(&job, &mut st, &[4, 5], 6, &mut fin), fin), (0, Some("stop")));
    assert_eq!(st.tokens, [1, 2, 3]);
    drop(job);
    assert_eq!(rx.iter().count(), 3);
}

#[test]
fn a_round_keeps_only_the_tokens_it_sent() {
    // Q4-21 (HX17): a stop among the accepted drafts ends the request unsent and is not kept (nor the drafts after it); a
    // length end keeps the token that reached it; a round that does not end keeps every accepted draft.
    let run = |max_tokens: usize, acc: &[u32], next: u32| {
        let (tx, rx) = mpsc::channel();
        let (class, marks, queued, yields) = Job::sched(crate::engine::Class::Interactive, &[1], 0);
        let job = Job {
            prompt: vec![1],
            salt: 0,
            max_tokens,
            stop_ids: vec![99],
            use_draft: true,
            sampling: None,
            top_k: 0,
            cancel: Arc::new(AtomicBool::new(false)),
            halt: Arc::default(),
            tx,
            trace: None,
            class,
            marks,
            queued,
            yields,
            anchors: Vec::new(),
            think: None,
            names: None,
            active: None,
        };
        let (mut st, mut fin) = (Stats::default(), None);
        let kept = emit_round(&job, &mut st, acc, next, &mut fin);
        drop(job);
        let sent: Vec<u32> = rx.iter().filter_map(|e| if let Event::Token(t) = e { Some(t) } else { None }).collect();
        (kept, fin, sent)
    };
    assert_eq!(run(100, &[1, 2, 99, 4], 5), (2, Some("stop"), vec![1, 2]));
    assert_eq!(run(100, &[1, 2], 99), (2, Some("stop"), vec![1, 2]));
    assert_eq!(run(2, &[1, 2, 3], 4), (2, Some("length"), vec![1, 2]));
    assert_eq!(run(100, &[1, 2, 3], 4), (3, None, vec![1, 2, 3, 4]));
    assert_eq!(run(100, &[], 99), (0, Some("stop"), vec![]));
}

/// The token at `pos` drawn from a whole logits row (the plain sampled path).
fn sample(l: &[f32], temp: f32, top_p: f32, top_k: u32, seed: u64, pos: u64) -> u32 {
    let sp = Sampling { temp, top_p, top_k, seed };
    let (w, mass) = sp.dist(host_cands(l, sp.span()));
    pick(&w, unit(seed, pos) * mass)
}

#[test]
fn draws_are_fixed_by_seed_and_position() {
    let l: Vec<f32> = (0..2000).map(|i| ((i * 7919) % 113) as f32 / 10.0).collect();
    for pos in [0u64, 1, 77, 1 << 40] {
        assert_eq!(sample(&l, 0.8, 0.9, 0, 5, pos), sample(&l, 0.8, 0.9, 0, 5, pos));
    }
    let a: Vec<u32> = (0..64).map(|p| sample(&l, 1.0, 1.0, 0, 5, p)).collect();
    let b: Vec<u32> = (0..64).map(|p| sample(&l, 1.0, 1.0, 0, 6, p)).collect();
    assert_ne!(a, b);
    assert!((0..10_000).map(|p| unit(3, p)).all(|u| (0.0..1.0).contains(&u)));
}

#[test]
fn top_p_keeps_the_smallest_likely_set() {
    // p(3) = 0.731 and p(9) = 0.269 at temperature 1; the other 4094 tokens hold about 1e-11 together.
    let mut l = vec![-20.0f32; 4096];
    l[3] = 6.0;
    l[9] = 5.0;
    assert!((0..500).all(|p| sample(&l, 1.0, 0.7, 0, 1, p) == 3));
    let picks: Vec<u32> = (0..500).map(|p| sample(&l, 1.0, 0.9, 0, 1, p)).collect();
    assert!(picks.contains(&3) && picks.contains(&9) && picks.iter().all(|&t| t == 3 || t == 9));
    // At temperature 3 the rest holds about 0.29: top_p 1 gives other tokens too.
    let picks: Vec<u32> = (0..2000).map(|p| sample(&l, 3.0, 1.0, 0, 1, p)).collect();
    assert!(picks.iter().any(|&t| t != 3 && t != 9));
}

#[test]
fn top_k_comes_before_top_p() {
    // Q4-21 (audit F4): weights 4, 3, 2, 1 (ids 10..13). top_k 2 keeps 10 and 11 only, whatever top_p; top_p 0.5 of the
    // top-2 mass (7) needs 10 alone (4 >= 3.5).
    let mut l = vec![f32::NEG_INFINITY; 64];
    for (i, w) in [(10usize, 4.0f32), (11, 3.0), (12, 2.0), (13, 1.0)] {
        l[i] = w.ln();
    }
    let picks: Vec<u32> = (0..4000).map(|p| sample(&l, 1.0, 1.0, 2, 9, p)).collect();
    assert!(picks.iter().all(|&t| t == 10 || t == 11) && picks.contains(&11));
    let n10 = picks.iter().filter(|&&t| t == 10).count() as f64 / 4000.0;
    assert!((n10 - 4.0 / 7.0).abs() < 0.03, "{n10}");
    assert!((0..500).all(|p| sample(&l, 1.0, 0.5, 2, 9, p) == 10));
    assert!((0..4000).map(|p| sample(&l, 1.0, 1.0, 0, 9, p)).any(|t| t == 13));
}

#[test]
fn candidates_stop_at_the_span() {
    // Tokens more than 20 nats (at temperature 1) below the largest are never drawn; at temperature 2 the span is 40.
    let mut l = vec![-30.0f32; 100];
    l[1] = 0.0;
    l[2] = -19.5;
    l[3] = f32::NAN;
    l[4] = f32::INFINITY;
    let (m, c) = host_cands(&l, 20.0);
    assert_eq!(m, 0.0);
    let mut ids: Vec<u32> = c.iter().map(|p| p.0).collect();
    ids.sort_unstable();
    assert_eq!(ids, [1, 2]);
    assert_eq!(host_cands(&l, 40.0).1.len(), 99 - 1);
    assert_eq!(host_cands(&[f32::NAN, f32::NEG_INFINITY], 20.0).1.len(), 0);
}

#[test]
fn non_finite_logits_are_never_drawn() {
    let mut l = vec![f32::NEG_INFINITY; 300];
    l[7] = 1.0;
    l[8] = f32::NAN;
    assert!((0..100).all(|p| sample(&l, 1.5, 1.0, 0, 2, p) == 7));
    assert!((0..100).all(|p| sample(&l, 1.5, 0.5, 0, 2, p) == 7));
}

#[test]
fn speculative_draws_follow_the_target() {
    // Q4-21 (ASTRAL_Q4_SPEC_SAMPLE): accept the draft's token with its target probability, else draw from the rest: each
    // outcome's frequency over 200,000 positions is the target's within 5 standard deviations, for a likely, an unlikely
    // and an impossible draft token.
    let w = [(5u32, 0.5f64), (6, 0.3), (7, 0.15), (8, 0.05)];
    let n = 200_000u64;
    for d in [5u32, 8, 99] {
        let mut count = [0u64; 4];
        let mut accepted = 0u64;
        for pos in 0..n {
            let t = match judge(&w, 1.0, d, 17, pos) {
                None => {
                    accepted += 1;
                    d
                }
                Some(x) => {
                    assert_ne!(x, d);
                    x
                }
            };
            count[w.iter().position(|p| p.0 == t).expect("a target token")] += 1;
        }
        for (k, &(_, p)) in w.iter().enumerate() {
            let f = count[k] as f64 / n as f64;
            assert!((f - p).abs() < 5.0 * (p * (1.0 - p) / n as f64).sqrt(), "draft {d}: token {k} {f} vs {p}");
        }
        let pd = w.iter().find(|p| p.0 == d).map_or(0.0, |p| p.1);
        assert!((accepted as f64 / n as f64 - pd).abs() < 0.01, "draft {d}: accepted {accepted}");
    }
}

#[test]
fn drawn_drafts_leave_the_targets_distribution() {
    // ASTRAL_Q4_DRAFT_TEMP: the draft draws from q, which misses one of the target's tokens and has one the target never gives; each
    // outcome's frequency is the target's within 5 standard deviations, and the accepted share is the sum of min(p, q).
    let w = [(5u32, 1.0f64), (6, 0.6), (7, 0.3), (8, 0.1)];
    let sp = Sampling { temp: 1.0, top_p: 1.0, top_k: 0, seed: 23 };
    let n = 200_000u64;
    for q in [[(5u32, 0.2f64), (6, 0.5), (8, 0.1), (99, 0.2)], [(99, 0.7), (98, 0.3), (97, 0.0), (5, 0.0)], [(5, 0.5), (6, 0.3), (7, 0.15), (8, 0.05)]] {
        let (mut count, mut accepted) = ([0u64; 4], 0u64);
        for pos in 0..n {
            let d = pick(&q, f64::from(sp.draw(0.5, pos - pos % 7).u[(pos % 7) as usize]));
            let t = judge_drawn(&w, 2.0, d, &q, sp.seed, pos - pos % 7 + 1 + pos % 7).unwrap_or_else(|| {
                accepted += 1;
                d
            });
            count[w.iter().position(|p| p.0 == t).expect("a target token")] += 1;
        }
        for (k, &(_, p)) in w.iter().enumerate() {
            let (f, p) = (count[k] as f64 / n as f64, p / 2.0);
            assert!((f - p).abs() < 5.0 * (p * (1.0 - p) / n as f64).sqrt(), "token {k}: {f} vs {p}");
        }
        let both: f64 = w.iter().map(|&(i, p)| q.iter().find(|q| q.0 == i).map_or(0.0, |q| q.1.min(p / 2.0))).sum();
        assert!((accepted as f64 / n as f64 - both).abs() < 0.01, "accepted {accepted} vs {both}");
    }
}

#[test]
fn rows_of_a_shared_proposal() {
    assert_eq!(block_rows(6, &[(true, 0.77), (false, 0.77)]), [4, 2]);
    assert_eq!(block_rows(5, &[(true, 0.77), (false, 0.77), (false, 0.77)]), [3, 1, 1]);
    assert_eq!(block_rows(4, &[(false, 0.5), (false, 0.5), (false, 0.5), (false, 0.5)]), [1; 4]);
    assert_eq!(block_rows(3, &[(false, 0.9), (false, 0.3)]), [3, 0]);
    assert!(block_rows(3, &[]).is_empty());
}

#[test]
fn rows_of_a_merged_verify() {
    let (a, b, c) = ([0.9f32, 0.8, 0.5, 0.2], [0.95f32, 0.4], [0.7f32]);
    // Every anchor first, then the interactive one's drafts, then the likeliest of the others.
    assert_eq!(share_rows(8, &[(true, &a[..]), (false, &b[..]), (false, &c[..])]), [4, 1, 0]);
    assert_eq!(share_rows(4, &[(true, &a[..]), (false, &b[..]), (false, &c[..])]), [1, 0, 0]);
    assert_eq!(share_rows(6, &[(false, &a[..]), (false, &b[..]), (false, &c[..])]), [2, 1, 0]);
    assert_eq!(share_rows(8, &[(false, &c[..]), (false, &[])]), [1, 0]);
}

/// Drives `Prefill` across every launch without a GPU session and returns the exact `left` reported before each launch.
fn trace_prefill_left(prompt_len: usize, start: usize, anchors: Vec<usize>, pc: Option<PrefixCache>, tmax: usize) -> Vec<usize> {
    let mut job = Job::new_for_test(vec![1u32; prompt_len]);
    job.anchors = anchors.clone();
    let mut pf = Prefill { anchors, next: 0, start, run: None, rest: false, endp: None, t0: Instant::now() };
    let mut seen = Vec::new();
    loop {
        seen.push(pf.left(job.prompt.len()));
        let mut run = match pf.run.take() {
            Some(r) => r,
            None => {
                let (range, marks) = pf.next_segment(&pc, &job);
                PrefillRun::plan(&job.prompt[range], &marks, tmax, pf.start).unwrap()
            }
        };
        run.advance().unwrap();
        if !run.is_done() {
            pf.run = Some(run);
            continue;
        }
        if pf.rest {
            break;
        }
        if let Some(&a) = pf.anchors.get(pf.next) {
            pf.start = a;
        }
    }
    seen
}

#[test]
fn pf_last_state_200k_api_anchor_ends_its_own_run() {
    // Supply the exact segmentation used by the model's cold 4096-anchor test.
    let (len, step) = (204_800, 4_096);
    let mut job = Job::new_for_test(vec![1; len]);
    job.anchors = vec![step];
    let anchors = spaced(job.anchors.iter().copied(), 1_024);
    let mut pf = Prefill { anchors, next: 0, start: 0, run: None, rest: false, endp: None, t0: Instant::now() };
    let pc = Some(PrefixCache::with_marks(8_192, step).with_end(256).with_end_inner(true).with_end_inner_min(65_536));
    let (anchor, marks) = pf.next_segment(&pc, &job);
    assert_eq!(anchor, 0..step);
    assert!(marks.is_empty() && !pf.rest);
    pf.start = anchor.end;
    let (rest, marks) = pf.next_segment(&pc, &job);
    assert_eq!(rest, step..len);
    assert!(pf.rest);
    assert_eq!(pf.endp, Some(204_544));
    let mut expected: Vec<_> = (1..=24).map(|i| 8_192 * i - step).collect();
    expected.push(204_544 - step);
    assert_eq!(marks, expected);
}

#[test]
fn prefill_left_is_exact_across_non_aligned_anchors_and_restores_preemption() {
    // Production tmax = 4096 with two non-aligned system anchors on a 14000-token prompt.
    let lefts = trace_prefill_left(14_000, 0, vec![1_500, 3_200], None, 4_096);
    assert_eq!(lefts, vec![14_000, 12_500, 10_800, 6_704, 2_608]);

    // Before launch 3 (rest starting at 3200), 10800 tokens remain (>= YIELD_MIN = 8192):
    // a short interactive request (cost 500) must preempt it (500 * 4 < 10800).
    // Under the old `first + launches * tmax` estimate, launch 3 saw `14000 - 2 * 4096 = 5808 < 8192` and refused to yield.
    let cur = engine::Waiting { class: Class::Interactive, cost: 14_000, waited: Duration::ZERO };
    let short = [engine::Waiting { class: Class::Interactive, cost: 500, waited: Duration::ZERO }];
    assert!(engine::yields_to(&cur, lefts[2], 0, &short));
    let old_estimate = 14_000usize.saturating_sub(2 * 4_096);
    assert!(!engine::yields_to(&cur, old_estimate, 0, &short));
}

#[test]
fn prefill_left_is_exact_across_multi_chunk_anchors() {
    // Anchor at 5000 splits into launches of 4096 and 904; subsequent rest starts at 5000.
    let lefts = trace_prefill_left(18_000, 0, vec![5_000], None, 4_096);
    assert_eq!(lefts, vec![18_000, 13_904, 13_000, 8_904, 4_808, 712]);
}

#[test]
fn prefill_left_is_exact_across_unaligned_endp_mark() {
    // ASTRAL_Q4_REUSE_END_IN: endp at 14000 - 256 = 13744 splits rest (3200..14000) into
    // chunks of 4096, 4096, 2352 (to endp), and 256 (tail after endp) with zero drift.
    let pc = PrefixCache::with_marks(8_192, 4_096).with_end(256).with_end_inner(true);
    let lefts = trace_prefill_left(14_000, 0, vec![1_500, 3_200], Some(pc), 4_096);
    assert_eq!(lefts, vec![14_000, 12_500, 10_800, 6_704, 2_608, 256]);
}

#[test]
fn prefill_left_is_exact_with_prefix_reuse_and_skipped_anchors() {
    // Prefix reuse starts at 2000; anchor 1500 <= 2000 is skipped, anchor 3500 is prefilled in one 1500-token launch.
    let lefts = trace_prefill_left(16_000, 2_000, vec![1_500, 3_500], None, 4_096);
    assert_eq!(lefts, vec![14_000, 12_500, 8_404, 4_308, 212]);
}

#[test]
fn host_partial_selection_and_zero_alloc_judge_match_full_sort() {
    // Original full-scan + full-sort distribution reference.
    let ref_dist = |l: &[f32], sp: &Sampling| -> (Vec<(u32, f64)>, f64) {
        let m = l.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        let mut c: Vec<(u32, f32)> = if m.is_finite() {
            let lo = m - sp.span();
            l.iter().enumerate().filter(|(_, x)| x.is_finite() && **x >= lo).map(|(i, &x)| (i as u32, x)).collect()
        } else {
            Vec::new()
        };
        c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if sp.top_k > 0 {
            c.truncate(sp.top_k as usize);
        }
        let inv = 1.0 / f64::from(sp.temp);
        let mut w: Vec<(u32, f64)> = c.into_iter().map(|(i, x)| (i, ((f64::from(x) - f64::from(m)) * inv).exp())).collect();
        let total: f64 = w.iter().map(|p| p.1).sum();
        if sp.top_p < 1.0 {
            let goal = f64::from(sp.top_p) * total;
            let mut acc = 0.0;
            if let Some(k) = w.iter().position(|p| {
                acc += p.1;
                acc >= goal
            }) {
                w.truncate(k + 1);
            }
        }
        let mass = w.iter().map(|p| p.1).sum();
        (w, mass)
    };
    let ref_judge = |w: &[(u32, f64)], mass: f64, d: u32, seed: u64, pos: u64| -> Option<u32> {
        let pd = w.iter().find(|p| p.0 == d).map_or(0.0, |p| p.1);
        if unit(seed ^ ACCEPT_SALT, pos) * mass < pd {
            return None;
        }
        let rest: Vec<(u32, f64)> = w.iter().copied().filter(|p| p.0 != d).collect();
        if rest.is_empty() {
            return Some(d);
        }
        let rm: f64 = rest.iter().map(|p| p.1).sum();
        Some(pick(&rest, unit(seed, pos) * rm))
    };

    // 1. Heavy ties across top_k boundary, signed zeros (-0.0 vs +0.0), and non-finite values.
    let mut tied = vec![-0.0f32; 128];
    for i in (0..128).step_by(3) {
        tied[i] = 0.0;
    }
    tied[5] = f32::NAN;
    tied[17] = f32::INFINITY;
    tied[19] = f32::NEG_INFINITY;
    tied[42] = 1.5;
    tied[99] = 1.5;
    tied[100] = 1.5;

    // 2. All non-finite values.
    let non_finite = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];

    // 3. Single finite value (tests judge when rest is empty).
    let single = vec![f32::NEG_INFINITY, f32::NAN, 3.25, f32::INFINITY];

    // 4. Dense pseudo-random row larger than SAMPLE_CAP with interspersed NaN/inf and ties.
    let mut dense: Vec<f32> = (0..(SAMPLE_CAP + 512)).map(|i| (((i * 2654435761) >> 16) % 257) as f32 * 0.125 - 16.0).collect();
    dense[0] = f32::NAN;
    dense[7] = f32::INFINITY;
    dense[13] = f32::NEG_INFINITY;

    // 5. Strictly ascending logits (worst case for bounded min-heap).
    let ascending: Vec<f32> = (0..256).map(|i| i as f32 * 0.25 - 30.0).collect();

    let rows: [&[f32]; 5] = [&tied, &non_finite, &single, &dense, &ascending];
    let mut scratch = SampleScratch::default();

    for (ri, row) in rows.iter().enumerate() {
        for &top_k in &[0u32, 1, 20, 40, SAMPLE_CAP as u32, SAMPLE_CAP as u32 + 5] {
            for &(temp, top_p) in &[(0.7f32, 0.9f32), (1.0, 0.95), (1.0, 1.0), (2.0, 0.8)] {
                let sp = Sampling { temp, top_p, top_k, seed: 42 + ri as u64 };
                let (rw, rmass) = ref_dist(row, &sp);
                let m = host_cands_into(row, sp.span(), sp.top_k as usize, &mut scratch.cands);
                let result = sp.dist_into(m, &mut scratch.cands, &mut scratch.weights);
                if rw.is_empty() {
                    assert!(result.is_none());
                    assert!(scratch.weights.is_empty());
                    continue;
                }
                let mass = result.unwrap();
                assert_eq!(scratch.weights, rw, "row {ri} top_k={top_k} temp={temp} top_p={top_p}");
                assert_eq!(mass.to_bits(), rmass.to_bits(), "row {ri} top_k={top_k} temp={temp} top_p={top_p}");
                for pos in 0..16u64 {
                    assert_eq!(pick(&scratch.weights, unit(sp.seed, pos) * mass), pick(&rw, unit(sp.seed, pos) * rmass));
                    let drafts = [0u32, 2, rw.first().map_or(0, |p| p.0), rw.last().map_or(0, |p| p.0), 999_999];
                    for d in drafts {
                        assert_eq!(judge(&scratch.weights, mass, d, sp.seed, pos), ref_judge(&rw, rmass, d, sp.seed, pos));
                    }
                }
            }
        }
    }
}

#[test]
fn sampling_rejects_invalid_target_rows_before_drawing_or_accepting() {
    let sp = Sampling { temp: 1.0, top_p: 1.0, top_k: 1, seed: 42 };
    let mut st = Stats::default();
    let mut scratch = SampleScratch::default();
    let invalid = || Ok(vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
    let empty = (f32::NEG_INFINITY, Some(vec![]));
    let single = (1.0, Some(vec![(7, 1.0)]));
    let fallback = (1.0, None);
    for source in [None, Some(&fallback), Some(&empty)] {
        assert!(sp.row_mass(source, invalid, &mut st, &mut scratch).unwrap().is_none());
        assert!(scratch.weights.is_empty());
    }
    assert_eq!(st.sample_full_rows, 1);
    for dist in [vec![], vec![vec![(7, 1.0)]]] {
        let round = Round { step: &[1, 7], dist: &dist, c0: 0, limit: 2 };
        for rows in [[empty.clone(), single.clone()], [single.clone(), empty.clone()], [single.clone(), fallback.clone()]] {
            assert!(judge_targets(&mut st, &sp, Some(&rows), |_| invalid(), &round, &mut scratch).unwrap().is_none());
        }
        let terminal = Round { limit: 1, ..round };
        let tail = [single.clone(), empty.clone()];
        assert_eq!(judge_targets(&mut st, &sp, Some(&tail), |_| panic!("unexpected readback"), &terminal, &mut scratch).unwrap(), Some((1, 7)));
        let failed = |_| Err(super::AstralError::Invalid("readback failed".into()));
        assert!(judge_targets(&mut st, &sp, None, failed, &round, &mut scratch).is_err());
        let rows = [single.clone(), single.clone()];
        assert_eq!(judge_targets(&mut st, &sp, Some(&rows), |_| panic!("unexpected readback"), &round, &mut scratch).unwrap(), Some((1, 7)));
        let rejected = Round { step: &[1, 3], dist: &[], c0: 0, limit: 2 };
        let rows = [single.clone(), empty.clone()];
        assert_eq!(judge_targets(&mut st, &sp, Some(&rows), |_| panic!("unexpected readback"), &rejected, &mut scratch).unwrap(), Some((0, 7)));
    }
    for x in [f32::NAN, f32::INFINITY, -1000.0] {
        assert!(sp.dist_into(0.0, &mut vec![(7, x)], &mut scratch.weights).is_none());
    }
}
