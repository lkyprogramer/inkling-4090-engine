// SPDX-License-Identifier: Apache-2.0
//! Admission beside a long interactive request.

use super::*;

#[test]
fn parked_requests_wait_for_real_slot_and_checkpoint_capacity() {
    // 214 and 417 previously lost the checkpoint allocation, 434 the slot itself.
    for seed in [214, 417, 434] {
        let seen = World::play(seed, 0, 1500);
        assert_eq!(seen.failed, 0, "seed {seed}: {:?}", seen.why);
    }
}

#[test]
fn branch_admission_and_restore_boundaries() {
    // Include the original miss/hit pair and one block either side of each threshold.
    for (blocks, hit, shared) in [(38, false, false), (38, true, false), (38, true, true)].into_iter().chain((30..=38).chain(49..=57).map(|n| (n, true, false))) {
        branch(blocks, hit, shared, false, false);
    }
    // An equally long shared prefix wins only while the old answer cannot fit.
    for blocks in [51, 52] {
        branch(blocks, true, true, false, false);
    }
}

#[test]
fn a_full_host_tier_cannot_force_a_short_branch_to_fail() {
    branch(60, true, false, true, false);
    branch(52, true, false, true, false);
    // A cold start would evict the longer answer. Only a shared hit fits the
    // last case, and even there one block for its checkpoint is missing.
    branch(53, true, false, true, false);
    branch(54, true, true, true, false);
}

#[test]
fn a_restore_error_is_not_a_capacity_miss() {
    branch(60, true, false, false, true);
    branch(38, true, true, false, true);
}

fn branch(blocks: usize, hit: bool, shared: bool, full: bool, fault: bool) {
    let blocked = full && matches!(blocks, 52 | 54);
    let mut w = World::new(6, 0);
    let b = &mut w.b;
    b.turns.as_mut().unwrap().max = 4;
    b.s = Session::new(blocks, 6, b.s.faults.clone());
    b.pc = Some(PrefixCache::with_marks(4096, 2048).with_cap(true));
    let pc = b.pc.as_mut().unwrap();
    let park = b.park.as_mut().unwrap();
    park.pooled = true;
    park.budget = blocks * BLOCK;
    park.pool_max = 2;
    let chunks = if blocked {
        1
    } else if full {
        2
    } else {
        4
    };
    park.host.as_mut().unwrap().hs.arena = Arena::new(chunks * CHUNK, CHUNK.next_multiple_of(ALIGN));
    let short = vec![1; ROWS];
    let old = vec![2; if blocked { 9 * ROWS } else { 17 * ROWS }];
    let positions = short.len() + old.len();
    b.s.reset().unwrap();
    assert!(b.s.reserve_rows(positions).unwrap());
    b.s.launch(&short).unwrap();
    pc.prefilled(&mut b.s, &short).unwrap();
    if shared {
        assert!(park.store(&mut b.s, &short, 0).unwrap());
    }
    let shared_only = shared && full;
    b.s.launch(&old).unwrap();
    pc.finished(&b.s, &short, &old);
    let mut chain = pc.take_chain().unwrap();
    let salt = chain.salt;
    if shared {
        assert_eq!(salt, 0);
    }
    if shared_only {
        drop(chain);
    } else {
        let ht = park.host.as_mut().unwrap();
        let ck = chain.take_checkpoint();
        let h = b.s.park_host_direct(ck.as_ref(), &mut ht.hs).unwrap().unwrap();
        park.lanes.put(residency::Lane { chain, state: Tier::Host(h), used: 0, at: Instant::now(), bg: true, lk: None });
    }
    b.s.reset().unwrap();
    let mut j = Job::new_for_test(vec![4; 16 * ROWS]);
    j.max_tokens = 1;
    j.class = if full { Class::Background } else { Class::Interactive };
    let mut a = new_turn(b, &[], j);
    begin(b, &mut a).unwrap();
    if full {
        while matches!(a.ph, Phase::Prefill(_)) {
            World::advance(b, &mut a, &w.rng).unwrap();
        }
    }
    w.run.push(a);
    if full {
        let mut j = Job::new_for_test(vec![5; 16 * ROWS]);
        j.class = if blocked { Class::Background } else { Class::Interactive };
        j.max_tokens = 1;
        let mut next = new_turn(b, &w.run, j);
        assert!(residency::begin_beside(b, &mut w.run, &mut next).unwrap());
        if blocked {
            while matches!(next.ph, Phase::Prefill(_)) {
                World::advance(b, &mut next, &w.rng).unwrap();
            }
        }
        w.run.push(next);
    }
    let mut branch = short.clone();
    branch.push(3);
    let mut j = Job::new_for_test(branch);
    j.max_tokens = 1;
    j.class = if full { Class::Interactive } else { Class::Background };
    j.salt = if hit { salt } else { salt + 1 };

    let before = w.run.len();
    let available = residency::room(b, &w.run, j.class, !full, None);
    let admitted = !(full && blocks <= 54) && available >= b.s.pool_need(j.prompt.len() + residency::ROWS_AHEAD);
    let restoring = hit && !shared_only && available >= b.s.pool_need(positions + residency::ROWS_AHEAD);
    if full {
        assert_eq!(restoring, matches!(blocks, 52 | 60));
    } else {
        // The 16K prefill has mapped 22 blocks and still needs four for growth and one
        // for its checkpoint. The short branch needs nine, the full 18K answer 25.
        assert_eq!(b.s.pool_bytes().0, (blocks - 22) * BLOCK);
        assert_eq!(available, (blocks - 27) * BLOCK);
        assert_eq!(admitted, blocks >= 36);
        assert_eq!(restoring, hit && blocks >= 52);
    }
    if fault {
        b.s.faults.one_in = 1;
    }
    w.rx.0.borrow_mut().push_back(j);
    admit(b, &w.rx, &mut w.run);
    if fault {
        assert_eq!(b.ended.len(), 1);
        assert!(b.ended[0].result.as_ref().unwrap_err().contains("a copy from the host"));
        assert_eq!(b.park.as_ref().unwrap().lanes.len(), 1);
        w.check();
        return;
    }
    assert!(b.ended.is_empty());
    assert!(matches!(w.run[0].place, Place::Aside(_) | Place::Here));
    assert_eq!(w.run.len(), before + usize::from(admitted), "blocks={blocks}");
    assert_eq!(w.rx.0.borrow().len(), usize::from(!admitted));

    assert_eq!(b.park.as_ref().unwrap().lanes.len(), usize::from(!shared_only && (!restoring || full)), "blocks={blocks}");
    if shared_only {
        let park = b.park.as_ref().unwrap();
        assert_eq!(park.pool.len(), 1);
        assert_eq!(park.pool.values().next().unwrap().pins, 0);
    }
    if admitted {
        assert_eq!(matches!(w.run[before].place, Place::Coming(_)), (restoring && !full) || shared);
    }
    if !full {
        // Cold and shared starts have not taken the checkpoint yet. A lane restore
        // has already taken it and must not be charged for another one.
        let used = match w.run.get(before).map(|a| &a.place) {
            None => 0,
            Some(Place::Here) if !restoring && !shared => 8,
            Some(Place::Coming(c)) if restoring => {
                assert!(matches!(c.from, residency::From::Own(_)) && c.ck.is_some());
                assert_eq!(c.slot.rows.n, 22);
                25
            }
            Some(Place::Coming(c)) if shared => {
                assert!(matches!(c.from, residency::From::Shared(_)) && c.ck.is_none());
                assert_eq!(c.slot.rows.n, 6);
                8
            }
            _ => panic!("wrong start for {blocks} blocks"),
        };
        assert_eq!(b.s.pool_bytes().0, (blocks - 22 - used) * BLOCK);
    }
    w.check();
    drain(&mut w);
    assert_eq!(w.b.ended.len(), before + 1);
    if hit && admitted && !restoring && !shared_only {
        let mut prompt = short;
        prompt.extend(old);
        prompt.push(5);
        let mut j = Job::new_for_test(prompt);
        j.salt = salt;
        j.max_tokens = 1;
        w.rx.0.borrow_mut().push_back(j);
        drain(&mut w);
        assert_eq!(w.b.ended.last().unwrap().reused, positions);
    }
    let free = w.b.s.free.clone();
    drop(w);
    assert_eq!(free.get(), blocks);
}

fn drain(w: &mut World) {
    for _ in 0..100 {
        if w.run.is_empty() && w.rx.0.borrow().is_empty() {
            return;
        }
        w.turn();
        w.check();
        assert!(w.b.ended.iter().all(|e| e.result.is_ok()));
    }
    panic!("jobs did not finish");
}

#[test]
fn resuming_a_running_request_waits_one_block_short_and_maps_the_longer_side() {
    // One short peer owns eight blocks and reserves four more. Admission checks two
    // 4K growth windows for the returning request, but only one is mapped now.
    // (prompt length, committed position, minimum pool blocks, mapped row blocks)
    for (prompt, pos, blocks, mapped) in [(1, 4095, 27, 8), (1, 4096, 27, 8), (1, 4097, 28, 9), (4097, 2048, 28, 9), (1, CAPACITY as usize - 1, 39, 24)] {
        let mut w = World::new(6, 0);
        let b = &mut w.b;
        b.s = Session::new(blocks, 6, b.s.faults.clone());
        b.pc = Some(PrefixCache::with_marks(4096, 2048).with_cap(true));
        let park = b.park.as_mut().unwrap();
        park.budget = blocks * BLOCK;
        park.host.as_mut().unwrap().hs.arena = Arena::new(2 * CHUNK, CHUNK.next_multiple_of(ALIGN));

        let mut job = Job::new_for_test(vec![1; prompt]);
        let decoding = pos > prompt;
        if decoding {
            job.max_tokens = pos;
        }
        let mut a = new_turn(b, &[], job);
        let id = a.id;
        begin(b, &mut a).unwrap();
        World::advance(b, &mut a, &w.rng).unwrap();
        if decoding {
            assert!(b.s.reserve_rows(pos).unwrap());
            a.st.tokens.resize(pos - prompt, 2);
            b.s.launch(&a.st.tokens).unwrap();
        }
        assert_eq!(b.s.committed() as usize, pos);
        assert_eq!(b.pc.as_ref().unwrap().has_checkpoint(), decoding);
        w.run.push(a);
        let mut peer = new_turn(b, &w.run, Job::new_for_test(vec![3]));
        assert!(residency::begin_beside(b, &mut w.run, &mut peer).unwrap());
        World::advance(b, &mut peer, &w.rng).unwrap();
        w.run.push(peer);
        assert!(residency::set_aside(b, &mut w.run, id).unwrap());

        let last = b.s.pooled_checkpoint().unwrap();
        let before = b.s.pool_bytes();
        back_from_host(b, &w.rx, &mut w.run);
        assert!(matches!(&w.run[0].place, Place::Host(h) if h.0.pos() as usize == pos));
        assert_eq!(b.s.pool_bytes(), before);
        assert!(b.ended.is_empty());
        drop(last);
        back_from_host(b, &w.rx, &mut w.run);
        let Place::Coming(c) = &w.run[0].place else { panic!("still blocked at {blocks} blocks") };
        assert_eq!(c.slot.rows.n, mapped);
        assert_eq!(c.ck.is_some(), decoding);
        assert_eq!(b.s.free.get(), blocks - 8 - FIXED - mapped - usize::from(decoding));
        w.check();
        drain(&mut w);
        assert_eq!(w.b.ended.len(), 2);
        let resumed = w.b.ended.iter().find(|e| e.id == id).unwrap();
        assert_eq!(resumed.result, Ok("stop"));
        assert_eq!(resumed.said.len(), pos.max(prompt) + 1);
        let free = w.b.s.free.clone();
        drop(w);
        assert_eq!(free.get(), blocks);
    }
}

#[test]
fn a_resident_continuation_waits_when_neither_background_slot_can_leave() {
    resident(5, false);
    // A short job fits directly even though the queue head cannot run.
    resident(9, true);
}

fn resident(free: usize, short: bool) {
    // Two 23-block turns and a 1K lane with its checkpoint.
    let blocks = 2 * 23 + 4 + free;
    let mut w = World::new(6, 0);
    let b = &mut w.b;
    b.turns.as_mut().unwrap().max = 4;
    b.s = Session::new(blocks, 6, b.s.faults.clone());
    b.pc = Some(PrefixCache::with_marks(4096, 2048).with_cap(true));
    let park = b.park.as_mut().unwrap();
    park.pooled = true;
    park.budget = blocks * BLOCK;
    park.host.as_mut().unwrap().hs.arena = Arena::new(CHUNK, CHUNK.next_multiple_of(ALIGN));

    let prefix = vec![1; ROWS];
    b.s.reset().unwrap();
    assert!(b.s.reserve_rows(ROWS).unwrap());
    b.s.launch(&prefix).unwrap();
    let pc = b.pc.as_mut().unwrap();
    pc.prefilled(&mut b.s, &prefix).unwrap();
    pc.finished(&b.s, &prefix, &[]);
    let chain = pc.take_chain().unwrap();
    assert!(chain.checkpoint().is_some());
    let salt = chain.salt;
    let fresh = b.s.fresh_state().unwrap().unwrap();
    let slot = b.s.swap_state(fresh).unwrap();
    park.lanes.put(residency::Lane { chain, state: Tier::Slot(slot), used: 0, at: Instant::now(), bg: false, lk: None });

    for token in [2, 3] {
        let mut j = Job::new_for_test(vec![token; 16 * ROWS]);
        j.class = Class::Background;
        j.max_tokens = 1;
        let mut a = new_turn(b, &w.run, j);
        if w.run.is_empty() {
            begin(b, &mut a).unwrap();
        } else {
            assert!(residency::begin_beside(b, &mut w.run, &mut a).unwrap());
        }
        while matches!(a.ph, Phase::Prefill(_)) {
            World::advance(b, &mut a, &w.rng).unwrap();
        }
        w.run.push(a);
    }

    let mut prompt = prefix;
    prompt.resize(8 * ROWS, 4);
    let mut large = Job::new_for_test(prompt);
    large.class = Class::Interactive;
    large.max_tokens = 1;
    large.salt = salt;
    assert_eq!(b.s.pool_bytes().0, free * BLOCK);
    assert!(residency::enough(b, &w.run, large.class, b.s.pool_need(large.prompt.len() + residency::ROWS_AHEAD), Some(&large)));
    w.rx.0.borrow_mut().push_back(large);
    if short {
        let mut small = Job::new_for_test(vec![7; 8]);
        small.class = Class::Interactive;
        small.max_tokens = 1;
        w.rx.0.borrow_mut().push_back(small);
    }
    admit(b, &w.rx, &mut w.run);
    assert!(b.ended.is_empty());
    assert_eq!(w.run.len(), 2 + usize::from(short));
    assert_eq!(w.rx.0.borrow().len(), 1);
    let lane = b.park.as_ref().unwrap().lanes.values().find(|l| l.chain.salt == salt).unwrap();
    assert!(matches!(lane.state, Tier::Slot(_)));
    assert!(lane.chain.checkpoint().is_some());
    w.check();
    drain(&mut w);
    assert_eq!(w.b.ended.len(), 3 + usize::from(short));
    assert_eq!(w.b.ended.iter().find(|e| e.said.len() >= 8 * ROWS && e.said[0] == 1).unwrap().reused, ROWS);
}
