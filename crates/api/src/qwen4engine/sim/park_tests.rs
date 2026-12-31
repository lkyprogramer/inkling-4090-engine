// SPDX-License-Identifier: Apache-2.0
//! Turn the shared mark stream's wait into a fallible operation while another state leaves.

use super::*;

fn two_requests(seed: u64) -> World {
    let mut w = World::new(seed, 0);
    let b = &mut w.b;
    let mut pc = PrefixCache::with_marks(4096, 2048).with_tails(1).with_cap(true);
    pc.reserve(&mut b.s, 4).unwrap();
    b.pc = Some(pc);
    // The asynchronous path only uses host chunks taken ahead of time.
    let hs = &mut b.park.as_mut().unwrap().host.as_mut().unwrap().hs;
    let e = hs.alloc(true).unwrap();
    hs.free(e);
    for token in [1, 2] {
        let mut job = Job::new_for_test(vec![token; 16]);
        job.class = Class::Interactive;
        job.max_tokens = 2;
        let mut a = new_turn(b, &w.run, job);
        if w.run.is_empty() {
            begin(b, &mut a).unwrap();
        } else {
            assert!(residency::begin_beside(b, &mut w.run, &mut a).unwrap());
        }
        assert!(World::advance(b, &mut a, &w.rng).unwrap().is_none());
        w.run.push(a);
    }
    w.check();
    w
}

#[test]
fn mark_wait_failure_during_parking_keeps_the_owner_and_the_host_balance() {
    for later in [false, true] {
        for cancel in [None, Some(0), Some(1)] {
            let mut w = two_requests(if later { 29 } else { 6 });
            let id = w.run[0].id;
            if later {
                assert!(residency::leave(&mut w.b, &mut w.run, id).unwrap());
            }
            let park = |w: &mut World| {
                if later {
                    residency::go_out(&mut w.b, &mut w.run, usize::MAX)
                } else {
                    residency::set_aside(&mut w.b, &mut w.run, id).map(|done| assert!(done))
                }
            };
            MARK_WAIT_FAILURES.set(1);
            let err = park(&mut w).unwrap_err();
            assert!(err.to_string().contains("mark stream wait"));
            assert_eq!(MARK_WAIT_FAILURES.get(), 0);
            assert!(matches!(w.run[1].place, Place::Here));
            assert!(matches!(w.run[0].place, Place::Aside(_)));
            assert!(w.b.park.as_ref().unwrap().out.is_none());
            w.check();
            if let Some(i) = cancel {
                let cancelled = w.run[i].id;
                end_turns(&mut w.b, &w.rx, &mut w.run, cancelled, Ok("cancelled"));
                assert_eq!(w.b.ended[0].id, cancelled);
            } else {
                if later {
                    assert!(residency::leave(&mut w.b, &mut w.run, id).unwrap());
                }
                park(&mut w).unwrap();
                assert!(matches!(w.run[0].place, Place::Host(_)));
            }
            w.check();
            for _ in 0..50 {
                if w.run.is_empty() {
                    break;
                }
                w.turn();
                w.check();
            }
            assert!(w.run.is_empty());
            assert_eq!(w.b.ended.len(), 2);
            assert_ne!(w.b.ended[0].id, w.b.ended[1].id);
            assert!(w.b.ended.iter().all(|e| e.result.is_ok()));
            assert_eq!(w.b.ended.iter().filter(|e| e.result == Ok("cancelled")).count(), usize::from(cancel.is_some()));
        }
    }
}

#[test]
fn a_mark_with_an_unconfirmed_copy_cannot_be_reused_after_a_switch() {
    let mut w = two_requests(29);
    let pc = w.b.pc.as_mut().unwrap();
    let mut owner = Held::default();
    assert_eq!(pc.marks().0, 1);
    pc.exchange(&mut owner);
    MARK_WAIT_FAILURES.set(2);
    assert!(pc.chain_of(Held::default()).is_err());
    pc.exchange(&mut owner);
    assert!(pc.take_chain().is_err());
    assert_eq!(MARK_WAIT_FAILURES.get(), 0);
    assert_eq!(pc.marks().0, 1);
    pc.release_marks(&mut owner).unwrap();
    assert_eq!(pc.marks().0, 0);
    pc.prefilled(&mut w.b.s, &w.run[1].job.prompt).unwrap();
    assert_eq!(pc.marks().0, 1);
}

#[test]
fn a_persistent_mark_error_cannot_strand_a_leaving_request() {
    let mut w = two_requests(29);
    let id = w.run[0].id;
    assert!(residency::leave(&mut w.b, &mut w.run, id).unwrap());
    MARK_WAIT_FAILURES.set(u32::MAX);
    assert!(residency::go_out(&mut w.b, &mut w.run, usize::MAX).is_err());
    w.check();
    for _ in 0..20 {
        if w.run.is_empty() {
            break;
        }
        w.turn();
        w.check();
    }
    MARK_WAIT_FAILURES.set(0);
    assert!(w.run.is_empty());
    assert_eq!(w.b.ended.len(), 2);
    assert_ne!(w.b.ended[0].id, w.b.ended[1].id);
}

#[test]
fn failed_slot_wait_holds_both_ends_until_the_copy_stream_drains() {
    for path in ["sync", "partial", "async", "cancel"] {
        let mut w = two_requests(6);
        let id = w.run[0].id;
        PARTIAL_COPY.set(path == "partial");
        if matches!(path, "async" | "cancel") {
            assert!(residency::leave(&mut w.b, &mut w.run, id).unwrap());
        }
        SLOT_WAIT_ERROR.set(true);
        match path {
            "sync" | "partial" => assert!(residency::set_aside(&mut w.b, &mut w.run, id).is_err()),
            "async" => {
                w.b.park.as_mut().unwrap().out.as_mut().unwrap().mv.faults.one_in = 1;
                assert!(residency::go_out(&mut w.b, &mut w.run, usize::MAX).is_err());
            }
            _ => end_turns(&mut w.b, &w.rx, &mut w.run, id, Ok("cancelled")),
        }
        w.check();
        assert_eq!(w.b.park.as_ref().unwrap().quarantined.len(), 1);
        move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
        w.check();
        assert_eq!(w.b.ended.len(), 1);
        assert_eq!(w.b.ended[0].id, id);
        assert_eq!(w.b.ended[0].result.is_err(), path != "cancel");
        assert_eq!(w.b.park.as_ref().unwrap().quarantined.len(), 1);
        SLOT_WAIT_ERROR.set(false);
        move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
        w.check();
        assert!(w.b.park.as_ref().unwrap().quarantined.is_empty());
        assert_eq!(w.b.park.as_ref().unwrap().host.as_ref().unwrap().hs.used(), 0);
        assert!(matches!(w.run[0].place, Place::Here));
    }
}

#[test]
fn failed_state_swap_settles_the_incoming_mark_before_discard() {
    let mut w = two_requests(6);
    let pending = w.run[1].id;
    let first = w.run[0].id;
    assert!(residency::activate(&mut w.b, &mut w.run, first));
    MARK_WAIT_FAILURES.set(1);
    SWAP_ERROR.set(true);
    end_turns(&mut w.b, &w.rx, &mut w.run, first, Ok("cancelled"));
    assert_eq!(MARK_WAIT_FAILURES.get(), 0);
    assert_eq!(w.b.ended.len(), 2);
    assert!(w.b.ended.iter().any(|e| e.id == pending && e.result.is_err()));
    w.check();
    w.b.pc.as_mut().unwrap().take_chain().unwrap();
    w.check();
}

#[test]
fn a_failed_stop_cannot_publish_an_incomplete_lane_copy() {
    let mut w = two_requests(6);
    let current = w.run[1].id;
    end_turns(&mut w.b, &w.rx, &mut w.run, current, Ok("stop"));
    let park = w.b.park.as_mut().unwrap();
    assert_eq!(park.lanes.len(), 1);
    // after_job may have returned every idle chunk. Write-ahead cannot grow the arena.
    let hs = &mut park.host.as_mut().unwrap().hs;
    let e = hs.alloc(true).unwrap();
    hs.free(e);
    w.b.turns.as_ref().unwrap().short.set(true);
    write_ahead(&mut w.b, &w.run).unwrap();
    let park = w.b.park.as_mut().unwrap();
    let residency::Goes::Lane(key) = park.out.as_ref().unwrap().what else { panic!("expected a lane copy") };
    SLOT_WAIT_ERROR.set(true);
    assert!(park.stop_out().is_err());
    assert!(park.pump_out(usize::MAX).is_err());
    SLOT_WAIT_ERROR.set(false);
    assert!(!park.pump_out(usize::MAX).unwrap());
    assert!(park.out.is_none());
    assert!(!park.copied(key));
    assert!(park.lanes.get(key).unwrap().on_device());
    w.check();
}

fn coming_own(seed: u64) -> (World, u64) {
    let mut w = two_requests(seed);
    let id = w.run[0].id;
    assert!(residency::set_aside(&mut w.b, &mut w.run, id).unwrap());
    assert!(matches!(w.run[0].place, Place::Host(_)));
    back_from_host(&mut w.b, &w.rx, &mut w.run);
    assert!(matches!(&w.run[0].place, Place::Coming(c) if matches!(c.from, residency::From::Own(_))));
    w.check();
    (w, id)
}

fn coming_shared(seed: u64) -> (World, u64) {
    let mut w = two_requests(seed);
    let prefix = w.run[1].job.prompt.to_vec();
    {
        let park = w.b.park.as_mut().unwrap();
        park.pool_max = 2;
        park.pool_min = 4;
        assert!(park.store(&mut w.b.s, &prefix, 0).unwrap());
    }
    let mut prompt = prefix;
    prompt.extend([3; 8]);
    let mut job = Job::new_for_test(prompt);
    job.class = Class::Interactive;
    job.max_tokens = 2;
    let mut a = new_turn(&mut w.b, &w.run, job);
    let id = a.id;
    assert!(residency::begin_beside(&mut w.b, &mut w.run, &mut a).unwrap());
    assert!(matches!(&a.place, Place::Coming(c) if matches!(c.from, residency::From::Shared(_))));
    w.run.push(a);
    w.check();
    (w, id)
}

// No parked lane is reclaimable in these sequences. A short request maps two
// fixed blocks and five row blocks, then takes one block at the end of prefill.
fn check_blocks(w: &World, mapped: usize, reserved: usize) {
    w.check();
    let free = w.b.s.total - mapped;
    assert_eq!(w.b.s.pool_bytes().0, free * BLOCK);
    assert_eq!(residency::room(&w.b, &w.run, Class::Background, true, None), (free - reserved) * BLOCK);
}

#[test]
fn cancelling_a_return_before_or_after_the_last_piece_releases_it_once() {
    for pace in [1, 4] {
        let mut w = two_requests(6);
        let id = w.run[0].id;
        check_blocks(&w, 16, 8);
        assert!(residency::leave(&mut w.b, &mut w.run, id).unwrap());
        check_blocks(&w, 16, 4);
        residency::go_out(&mut w.b, &mut w.run, usize::MAX).unwrap();
        check_blocks(&w, 8, 4);
        back_from_host(&mut w.b, &w.rx, &mut w.run);
        check_blocks(&w, 16, 8);
        w.b.turns.as_mut().unwrap().pace = pace;
        move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
        let Place::Coming(c) = &w.run[0].place else { panic!("expected a return awaiting completion") };
        assert_eq!(c.mv.left, (4 - pace) * BLOCK);
        assert!(c.ck.is_some() && !runs(&w.run[0]));
        check_blocks(&w, 16, 8);
        for _ in 0..2 {
            end_turns(&mut w.b, &w.rx, &mut w.run, id, Ok("cancelled"));
            check_blocks(&w, 8, 4);
            assert_eq!(w.b.park.as_ref().unwrap().host.as_ref().unwrap().hs.used(), 0);
            assert_eq!(w.b.ended.len(), 1);
            assert_eq!(w.b.ended[0].result, Ok("cancelled"));
        }
    }
}

#[test]
fn cancelling_one_reader_keeps_the_other_pin_and_the_prefill_checkpoint_budget() {
    let (mut w, first) = coming_shared(6);
    let aside = w.run[0].id;
    check_blocks(&w, 23, 13);
    // Leave just one host block. Parking takes it, fails on the next one and
    // must put it back without evicting the pinned prefix or losing the slot.
    let hs = &mut w.b.park.as_mut().unwrap().host.as_mut().unwrap().hs;
    let mut busy = Vec::new();
    while let Some(e) = hs.alloc(true) {
        busy.push(e);
    }
    hs.free(busy.pop().unwrap());
    let before = hs.used();
    assert!(!residency::set_aside(&mut w.b, &mut w.run, aside).unwrap());
    let hs = &mut w.b.park.as_mut().unwrap().host.as_mut().unwrap().hs;
    assert_eq!(hs.used(), before);
    for e in busy {
        hs.free(e);
    }
    check_blocks(&w, 23, 13);
    assert!(residency::set_aside(&mut w.b, &mut w.run, aside).unwrap());
    check_blocks(&w, 15, 9);

    let job = Job::new_for_test(w.run.last().unwrap().job.prompt.to_vec());
    let mut second = new_turn(&mut w.b, &w.run, job);
    let id = second.id;
    assert!(residency::begin_beside(&mut w.b, &mut w.run, &mut second).unwrap());
    w.run.push(second);
    check_blocks(&w, 22, 14);
    assert_eq!(w.b.park.as_ref().unwrap().pool.values().next().unwrap().pins, 2);
    w.b.turns.as_mut().unwrap().pace = 1;
    move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
    assert!(matches!(&w.run[2].place, Place::Coming(c) if c.mv.left == 2 * BLOCK));
    end_turns(&mut w.b, &w.rx, &mut w.run, first, Ok("cancelled"));
    check_blocks(&w, 15, 9);
    assert!(!w.b.park.as_mut().unwrap().drop_shared());
    move_along(&mut w.b, &w.rx, &mut w.run, f64::INFINITY);
    assert!(w.b.park.as_mut().unwrap().drop_shared());
    check_blocks(&w, 15, 9);
    assert!(prepare(&mut w.b, &w.rx, &mut w.run, id).unwrap().1);
    check_blocks(&w, 15, 9);
    let a = w.run.iter_mut().find(|a| a.id == id).unwrap();
    assert_eq!(a.st.reused, 16);
    World::advance(&mut w.b, a, &w.rng).unwrap();
    check_blocks(&w, 16, 8);
}

#[test]
fn failed_back_wait_quarantines_own_restore_until_back_stream_drains() {
    for path in ["cancel", "pump"] {
        let (mut w, id) = coming_own(6);
        let used = w.b.park.as_ref().unwrap().host.as_ref().unwrap().hs.used();
        let free = w.b.s.free.get();
        assert!(used > 0);
        BACK_WAIT_ERROR.set(true);
        if path == "cancel" {
            end_turns(&mut w.b, &w.rx, &mut w.run, id, Ok("cancelled"));
        } else {
            let Place::Coming(c) = &mut w.run[0].place else { panic!("expected Place::Coming") };
            c.mv.faults.one_in = 1;
            move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
        }
        w.check();
        assert_eq!(w.b.park.as_ref().unwrap().quarantined_back.len(), 1);
        assert_eq!(w.b.park.as_ref().unwrap().host.as_ref().unwrap().hs.used(), used);
        assert_eq!(w.b.s.free.get(), free);
        assert_eq!(w.b.ended.len(), 1);
        assert_eq!(w.b.ended[0].id, id);
        assert_eq!(w.b.ended[0].result.is_err(), path == "pump");
        // Still blocked while ht.back cannot synchronize.
        move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
        w.check();
        assert_eq!(w.b.park.as_ref().unwrap().quarantined_back.len(), 1);
        assert_eq!(w.b.park.as_ref().unwrap().host.as_ref().unwrap().hs.used(), used);
        assert_eq!(w.b.s.free.get(), free);
        // Once ht.back drains, reaping frees both ends.
        BACK_WAIT_ERROR.set(false);
        move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
        w.check();
        assert!(w.b.park.as_ref().unwrap().quarantined_back.is_empty());
        assert_eq!(w.b.park.as_ref().unwrap().host.as_ref().unwrap().hs.used(), 0);
        assert!(w.b.s.free.get() > free);
    }
}

#[test]
fn failed_back_wait_keeps_shared_prefix_pinned_until_back_stream_drains() {
    for path in ["cancel", "pump"] {
        let (mut w, id) = coming_shared(6);
        let free = w.b.s.free.get();
        let pins = |w: &World| w.b.park.as_ref().unwrap().pool.values().map(|e| e.pins).sum::<usize>();
        assert_eq!(pins(&w), 1);
        BACK_WAIT_ERROR.set(true);
        if path == "cancel" {
            end_turns(&mut w.b, &w.rx, &mut w.run, id, Ok("cancelled"));
        } else {
            let a = w.run.iter_mut().find(|a| a.id == id).unwrap();
            let Place::Coming(c) = &mut a.place else { panic!("expected Place::Coming") };
            c.mv.faults.one_in = 1;
            move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
        }
        w.check();
        assert_eq!(w.b.park.as_ref().unwrap().quarantined_back.len(), 1);
        assert_eq!(pins(&w), 1);
        assert!(!w.b.park.as_mut().unwrap().drop_shared());
        assert_eq!(w.b.s.free.get(), free);
        assert_eq!(w.b.ended.len(), 1);
        assert_eq!(w.b.ended[0].id, id);
        assert_eq!(w.b.ended[0].result.is_err(), path == "pump");
        // Still pinned while ht.back cannot synchronize.
        move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
        w.check();
        assert_eq!(pins(&w), 1);
        assert!(!w.b.park.as_mut().unwrap().drop_shared());
        // Once ht.back drains, reaping unpins the shared prefix and releases the slot.
        BACK_WAIT_ERROR.set(false);
        move_along(&mut w.b, &w.rx, &mut w.run, 8.0);
        w.check();
        assert!(w.b.park.as_ref().unwrap().quarantined_back.is_empty());
        assert_eq!(pins(&w), 0);
        assert!(w.b.s.free.get() > free);
        assert!(w.b.park.as_mut().unwrap().drop_shared());
        w.check();
    }
}

#[test]
fn copy_and_back_quarantines_reap_independently() {
    let (mut w, back_id) = coming_own(6);
    BACK_WAIT_ERROR.set(true);
    end_turns(&mut w.b, &w.rx, &mut w.run, back_id, Ok("cancelled"));
    assert_eq!(w.b.park.as_ref().unwrap().quarantined_back.len(), 1);
    // Add another request so we can also quarantine a copy on ht.copy.
    let mut job = Job::new_for_test(vec![4; 16]);
    job.class = Class::Interactive;
    job.max_tokens = 2;
    let mut a = new_turn(&mut w.b, &w.run, job);
    assert!(residency::begin_beside(&mut w.b, &mut w.run, &mut a).unwrap());
    assert!(World::advance(&mut w.b, &mut a, &w.rng).unwrap().is_none());
    w.run.push(a);
    let copy_id = w.run[0].id;
    assert!(residency::leave(&mut w.b, &mut w.run, copy_id).unwrap());
    SLOT_WAIT_ERROR.set(true);
    end_turns(&mut w.b, &w.rx, &mut w.run, copy_id, Ok("cancelled"));
    w.check();
    assert_eq!(w.b.park.as_ref().unwrap().quarantined.len(), 1);
    assert_eq!(w.b.park.as_ref().unwrap().quarantined_back.len(), 1);
    // Recovering ht.back reaps quarantined_back even while ht.copy still fails.
    BACK_WAIT_ERROR.set(false);
    reap_failed_copies(&mut w.b);
    w.check();
    assert!(w.b.park.as_ref().unwrap().quarantined_back.is_empty());
    assert_eq!(w.b.park.as_ref().unwrap().quarantined.len(), 1);
    // Recovering ht.copy reaps quarantined.
    SLOT_WAIT_ERROR.set(false);
    reap_failed_copies(&mut w.b);
    w.check();
    assert!(w.b.park.as_ref().unwrap().quarantined.is_empty());
    assert_eq!(w.b.park.as_ref().unwrap().host.as_ref().unwrap().hs.used(), 0);
}

#[test]
fn park_drop_retains_quarantined_back_buffers_when_back_stream_never_drains() {
    for drained in [false, true] {
        let (mut w, id) = coming_own(6);
        BACK_WAIT_ERROR.set(true);
        end_turns(&mut w.b, &w.rx, &mut w.run, id, Ok("cancelled"));
        w.check();
        assert_eq!(w.b.park.as_ref().unwrap().quarantined_back.len(), 1);
        let free = w.b.s.free.clone();
        let alive = w.b.s.alive.clone();
        let free_before = free.get();
        let alive_before = Rc::strong_count(&alive);
        BACK_WAIT_ERROR.set(!drained);
        drop(w.b.park.take());
        BACK_WAIT_ERROR.set(false);
        if drained {
            assert!(free.get() > free_before);
            assert!(Rc::strong_count(&alive) < alive_before);
        } else {
            assert_eq!(free.get(), free_before);
            assert_eq!(Rc::strong_count(&alive), alive_before);
        }
    }
}
