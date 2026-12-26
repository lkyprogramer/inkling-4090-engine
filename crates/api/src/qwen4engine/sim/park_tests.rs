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
