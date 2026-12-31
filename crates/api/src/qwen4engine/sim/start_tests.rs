// SPDX-License-Identifier: Apache-2.0
//! Compare the read-only pool decision with the state that actually opens beside a running prefill.

use super::*;
use residency::{choose_start, room_balance, Charge, Lane, Start, StartCheck};
use std::collections::HashSet;

/// A branch one row past a 1K checkpoint. The host holds the entire 18K history.
/// Optionally add a resident continuation (no checkpoint) and a shared 1K copy.
fn branch(blocks: usize, resident: usize, shared: bool) -> (World, Job) {
    let mut w = World::new(6, 0);
    let b = &mut w.b;
    b.turns.as_mut().unwrap().max = 4;
    b.s = Session::new(blocks, 6, b.s.faults.clone());
    b.pc = Some(PrefixCache::with_marks(4096, 2048).with_cap(true));
    let pc = b.pc.as_mut().unwrap();
    let park = b.park.as_mut().unwrap();
    park.budget = blocks * BLOCK;
    park.pool_max = 1;
    park.host.as_mut().unwrap().hs.arena = Arena::new(4 * CHUNK, CHUNK.next_multiple_of(ALIGN));

    let mut prefix = vec![1; ROWS];
    let answer = vec![2; 17 * ROWS];
    b.s.reset().unwrap();
    assert!(b.s.reserve_rows(prefix.len() + answer.len()).unwrap());
    b.s.launch(&prefix).unwrap();
    pc.prefilled(&mut b.s, &prefix).unwrap();
    if shared {
        assert!(park.store(&mut b.s, &prefix, 0).unwrap());
    }
    b.s.launch(&answer).unwrap();
    pc.finished(&b.s, &prefix, &answer);
    let mut chain = pc.take_chain().unwrap();
    let h = park.park_direct(&mut b.s, &chain).unwrap().unwrap();
    drop(chain.take_checkpoint());
    park.lanes.put(Lane { chain, state: Tier::Host(h), used: 0, at: Instant::now(), bg: true });
    b.s.reset().unwrap();
    if resident != 0 {
        let tokens = prefix[..resident].to_vec();
        assert!(b.s.reserve_rows(resident).unwrap());
        b.s.launch(&tokens).unwrap();
        let fresh = b.s.fresh_state().unwrap().unwrap();
        let slot = b.s.swap_state(fresh).unwrap();
        park.lanes.put(Lane { chain: Chain::prefix(tokens, 0), state: Tier::Slot(slot), used: 0, at: Instant::now(), bg: false });
    }
    let mut peer = Job::new_for_test(vec![4; 16 * ROWS]);
    peer.class = Class::Background;
    let mut a = new_turn(b, &[], peer);
    begin(b, &mut a).unwrap();
    w.run.push(a);
    w.check();
    prefix.push(3);
    let mut job = Job::new_for_test(prefix);
    job.class = Class::Background;
    (w, job)
}

#[test]
fn checked_candidates_match_the_opened_state() {
    // Total blocks, resident hit, shared present, actual start, reused rows.
    for (blocks, resident, shared, expected, reused) in [
        (35, 0, true, "wait", 0),
        (38, 0, false, "", 0),
        (38, 0, true, "switched-pool", ROWS),
        (52, 0, true, "switched-host", ROWS),
        (41, ROWS / 2, false, "switched", ROWS / 2),
        (41, ROWS / 2, true, "switched-pool", ROWS),
        (55, ROWS / 2, true, "switched-host", ROWS),
        // Ties go to the newest lane, then to a lane over a shared prefix.
        (55, ROWS, true, "switched", ROWS),
    ] {
        let (mut w, job) = branch(blocks, resident, shared);
        let park = w.b.park.as_ref().unwrap();
        let host = park.lanes.find(|l| !l.on_device()).unwrap();
        let room = room_balance(&w.b, &w.run, job.class, true, None);
        let available = room.available();
        assert_eq!(room, residency::Room { free: (blocks - 22 - 3 * usize::from(resident != 0)) * BLOCK, lanes: 0, aside: 0, growth: 5 * BLOCK });
        let prompt = job.prompt.len();
        let mut checked = Vec::new();
        eprintln!("blocks={blocks} block_bytes={BLOCK} prompt_rows={prompt} {room:?}");
        let source = |start| match start {
            Start::Cold => "cold",
            Start::Shared(_) => "shared",
            Start::Lane(k) if k == host => "host",
            Start::Lane(_) => "resident",
        };
        let plan = choose_start(&w.b, &w.run, &job, true, |start, hit, check| {
            let old = match start {
                Start::Lane(k) => match &park.lanes.get(k).unwrap().state {
                    Tier::Host(h) => h.pos(),
                    Tier::Slot(sl) => sl.pos(),
                    Tier::Dev { .. } => unreachable!(),
                },
                Start::Shared(_) => hit as u32,
                Start::Cold => 0,
            };
            let result = if check.fits() { "fits" } else { "insufficient_room" };
            eprintln!("  {start:?} source={} hit={hit} remaining={} old_rows={old} {check:?} {result}", source(start), prompt - hit);
            checked.push((start, hit, check));
        });
        eprintln!("  selected={} choice_and_protected_host={plan:?}", plan.map_or("wait", |(s, _)| source(s)));
        let cold = StartCheck { charge: Charge::Prompt, rows: 5121, need: 9 * BLOCK, available };
        assert_eq!(checked[0], (Start::Cold, 0, cold));
        let restore = if blocks == 35 { cold } else { StartCheck { charge: Charge::Restore, rows: 22 * ROWS, need: 25 * BLOCK, available } };
        assert_eq!(checked[1], (Start::Lane(host), ROWS, restore));
        assert_eq!(checked.len(), 2 + usize::from(resident != 0) + usize::from(shared && blocks != 35));
        let target = match expected {
            "wait" => None,
            "" => Some(Start::Cold),
            "switched" => Some(Start::Lane(park.lanes.find(Lane::on_device).unwrap())),
            "switched-host" => Some(Start::Lane(host)),
            "switched-pool" => Some(Start::Shared(park.pool.find(|_| true).unwrap())),
            _ => unreachable!(),
        };
        assert_eq!(plan, target.map(|s| (s, matches!(blocks, 38 | 41).then_some(host))));
        assert_eq!(park.pool.values().map(|e| e.hits + e.pins as u64).sum::<u64>(), 0);
        w.check();

        w.rx.0.borrow_mut().push_back(job);
        admit(&mut w.b, &w.rx, &mut w.run);
        w.check();
        assert!(w.b.ended.is_empty());
        if target.is_none() {
            assert_eq!((w.run.len(), w.rx.0.borrow().len()), (1, 1));
            continue;
        }
        let a = &w.run[1];
        let id = a.id;
        assert_eq!(a.st.park, expected);
        let after = room_balance(&w.b, &w.run, Class::Interactive, false, None);
        assert_eq!(after.growth, if expected == "switched-host" { 9 * BLOCK } else { 10 * BLOCK });
        assert_eq!(after.aside, if matches!(a.place, Place::Here) { 22 * BLOCK } else { 0 });
        if expected == "switched-pool" {
            assert!(!w.b.park.as_mut().unwrap().drop_shared());
        }
        move_along(&mut w.b, &w.rx, &mut w.run, f64::INFINITY);
        assert_eq!(prepare(&mut w.b, &w.rx, &mut w.run, id), Some((Class::Background, true)));
        assert_eq!(w.run.last().unwrap().st.reused, reused);
        assert_eq!(w.b.s.committed(), reused as u64);
        w.check();
    }
}

#[test]
fn resident_credit_excludes_its_own_blocks_and_keeps_the_firm_lane() {
    for (blocks, at_once) in [(35, false), (35, true), (36, false), (36, true)] {
        let (mut w, job) = branch(blocks, ROWS / 2, true);
        let park = w.b.park.as_ref().unwrap();
        let resident = park.lanes.find(Lane::on_device).unwrap();
        let host = park.lanes.find(|l| !l.on_device()).unwrap();
        let shared = park.pool.find(|_| true).unwrap();
        assert_eq!(residency::firm(park, &w.run, job.class), Some(resident));
        let extra = (blocks - 30) * BLOCK;
        assert_eq!(residency::room(&w.b, &w.run, job.class, false, None), extra);
        let mut checks = Vec::new();
        let plan = choose_start(&w.b, &w.run, &job, true, |_, _, check| checks.push(check));
        assert_eq!(checks.len(), 3);
        assert_eq!(checks[2], StartCheck { charge: Charge::Grow, rows: 5121, need: 6 * BLOCK, available: extra });
        assert_eq!(plan, (blocks == 36).then_some((Start::Lane(resident), Some(host))));
        assert_eq!(choose_start(&w.b, &w.run, &job, false, |_, _, _| {}), plan);

        // An interactive peer removes the protection. The three uncopied blocks can now fund a fresh slot only
        // when an immediate move is allowed. At 36 blocks the 1K shared hit then beats the resident 512 rows.
        w.run[0].job.class = Class::Interactive;
        assert_eq!(residency::firm(park, &w.run, job.class), None);
        assert_eq!(residency::room(&w.b, &w.run, job.class, false, None), extra + 3 * BLOCK);
        assert_eq!(residency::room(&w.b, &w.run, job.class, false, Some(resident)), extra);
        assert_eq!(residency::room(&w.b, &w.run, job.class, true, None), extra);
        assert_eq!(choose_start(&w.b, &w.run, &job, true, |_, _, _| {}), plan);
        let immediate = choose_start(&w.b, &w.run, &job, false, |_, _, _| {});
        assert_eq!(immediate, (blocks == 36).then_some((Start::Shared(shared), Some(host))));

        w.b.turns.as_mut().unwrap().at_once = at_once;
        w.rx.0.borrow_mut().push_back(job);
        admit(&mut w.b, &w.rx, &mut w.run);
        assert_eq!(w.run.len(), 1 + usize::from(blocks == 36));
        assert_eq!(w.rx.0.borrow().len(), usize::from(blocks == 35));
        assert!(w.b.ended.is_empty());
        assert!(w.b.park.as_ref().unwrap().lanes.get(host).is_some());
        w.check();
        if blocks == 35 {
            continue;
        }
        let a = &w.run[1];
        let id = a.id;
        if at_once {
            assert!(matches!(&a.place, Place::Coming(c) if matches!(c.from, residency::From::Shared(k) if k == shared)));
            assert_eq!(a.st.park, "switched-pool");
        } else {
            assert!(matches!(a.place, Place::Here));
            assert_eq!(a.st.park, "switched");
        }
        move_along(&mut w.b, &w.rx, &mut w.run, f64::INFINITY);
        assert_eq!(prepare(&mut w.b, &w.rx, &mut w.run, id), Some((Class::Background, true)));
        assert_eq!(w.run.last().unwrap().st.reused, if at_once { ROWS } else { ROWS / 2 });
        w.check();
    }
}

#[test]
fn salt_and_checkpoint_identity_filter_hits_before_ranking() {
    let (mut w, mut job) = branch(55, ROWS / 2, true);
    job.salt = 1;
    let mut seen = Vec::new();
    assert_eq!(choose_start(&w.b, &w.run, &job, true, |s, _, _| seen.push(s)), Some((Start::Cold, None)));
    assert_eq!(seen, [Start::Cold]);
    job.salt = 0;
    let park = w.b.park.as_mut().unwrap();
    let host = park.lanes.find(|l| !l.on_device()).unwrap();
    let shared = park.pool.find(|_| true).unwrap();
    let Tier::Host(h) = &mut park.lanes.get_mut(host).unwrap().state else { unreachable!() };
    h.chain.as_mut().unwrap().run = RunId::NONE;
    seen.clear();
    assert_eq!(choose_start(&w.b, &w.run, &job, true, |s, _, _| seen.push(s)), Some((Start::Shared(shared), None)));
    assert!(!seen.contains(&Start::Lane(host)));
    w.check();
}

#[test]
fn enough_skips_host_lanes_when_not_fresh_and_signals_short_in_single_pass() {
    // 1) When !fresh and only a Tier::Host lane matches the prefix, enough() skips host lanes and returns false.
    let (w, job) = branch(35, 0, true);
    let need = w.b.s.pool_need(job.prompt.len() + residency::ROWS_AHEAD);
    assert!(need > residency::room(&w.b, &w.run, job.class, true, None));
    assert!(!residency::enough(&w.b, &w.run, job.class, need, Some(&job)));
    assert!(!w.b.turns.as_ref().unwrap().short.get());

    // 2) Background job with an uncopied reclaimable resident lane:
    //    - At blocks=36 with an interactive peer, room(copied=true)=6*BLOCK < need=9*BLOCK, room(copied=false)=9*BLOCK >= need.
    //    - With a matching resident lane (3*BLOCK): grow_need=6*BLOCK <= room(copied=true, Some(resident))=6*BLOCK, so it fits NOW
    //      without setting t.short.
    let (mut w, job) = branch(36, ROWS / 2, true);
    w.run[0].job.class = Class::Interactive;
    let need = w.b.s.pool_need(job.prompt.len() + residency::ROWS_AHEAD);
    assert!(residency::enough(&w.b, &w.run, job.class, need, Some(&job)));
    assert!(!w.b.turns.as_ref().unwrap().short.get());

    //    - With a non-matching prompt (salt=1), resident lane does not match, so copied=true fails, while cold start with copied=false
    //      fits (room_all == 9*BLOCK >= need): enough() sets t.short = true and returns false.
    let mut miss = job;
    miss.salt = 1;
    assert!(!residency::enough(&w.b, &w.run, miss.class, need, Some(&miss)));
    assert!(w.b.turns.as_ref().unwrap().short.get());

    //    - When park.out is already Some(...), enough() skips the copied=false check and leaves t.short false.
    write_ahead(&mut w.b, &w.run).unwrap();
    assert!(w.b.park.as_ref().unwrap().out.is_some());
    assert!(!w.b.turns.as_ref().unwrap().short.get());
    assert!(!residency::enough(&w.b, &w.run, miss.class, need, Some(&miss)));
    assert!(!w.b.turns.as_ref().unwrap().short.get());
}

#[test]
fn enough_answers_as_the_plan_does() {
    let mut seen = HashSet::new();
    for blocks in 35..=42 {
        // The last one: a background conversation, which may leave the device once it has a host copy.
        for (resident, bg) in [(0, false), (ROWS / 2, false), (ROWS, false), (ROWS, true)] {
            for (class, salt) in [(Class::Background, 0), (Class::Background, 1), (Class::Interactive, 0)] {
                let (mut w, mut job) = branch(blocks, resident, true);
                (job.class, job.salt) = (class, salt);
                w.b.park.as_mut().unwrap().lanes.iter_mut().for_each(|(_, l)| l.bg |= bg);
                let need = w.b.s.pool_need(job.prompt.len() + residency::ROWS_AHEAD);
                let plan = |copied| choose_start(&w.b, &w.run, &job, copied, |_, _, _| {}).map(|p| p.0);
                let now = plan(class == Class::Background);
                let case = format!("{blocks} blocks, {resident} resident rows (background {bg}), {class:?}, salt {salt}: {now:?}");
                assert_eq!(residency::enough(&w.b, &w.run, class, need, Some(&job)), now.is_some(), "{case}");
                // It asks for copies when only they are missing.
                let short = class == Class::Background && now.is_none() && plan(false).is_some();
                assert_eq!(w.b.turns.as_ref().unwrap().short.get(), short, "{case}");
                let cold = need <= residency::room(&w.b, &w.run, class, class == Class::Background, None);
                seen.insert((now.is_some(), cold, short));
            }
        }
    }
    // Room for a cold start, only for the parked conversation's continuation, after copies, and none.
    for case in [(true, true, false), (true, false, false), (false, false, true), (false, false, false)] {
        assert!(seen.contains(&case), "{case:?} not met: {seen:?}");
    }
}
