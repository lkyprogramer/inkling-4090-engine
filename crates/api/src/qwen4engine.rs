// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Q4-15: the engine thread for Qwen4. One session, with an optional DFlash2 draft, runs one request at a time:
//! a greedy request in speculative rounds (anchor and drafts verified in one launch, then committed) or in plain
//! steps, a sampled one in plain steps drawn on the host. The prefill asks for a cancel before every launch, and a
//! request ends at its first stop token: nothing runs after it.

use crate::engine::{Engine, Event, Job};
use astral_core::{AstralError, Result};
use astral_model::qwen4::draft_ref::DraftSpec;
use astral_model::qwen4::session::{PrefixCache, Session, Weights};
use serde_json::json;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    /// Release directory (weights and `tokenizer-compat/`).
    pub dir: PathBuf,
    /// DFlash2 draft directory; None: no draft.
    pub draft: Option<PathBuf>,
    /// Context capacity (positions), rounded up to the QSA block.
    pub ctx: u32,
    /// Tokens per prefill launch.
    pub tmax: usize,
    /// Requests waiting beyond the running one.
    pub queue: usize,
}

/// The session and the tokens one speculative round verifies (anchor and drafts; 1 without a draft).
struct Backend {
    s: Session,
    block: usize,
    /// Q4-18 (`ASTRAL_Q4_REUSE=1`, default off): the computed prefix kept between requests.
    pc: Option<PrefixCache>,
}

/// Loads the model on a new engine thread and returns once it is ready to serve.
pub fn start(cfg: Qwen4Config) -> Result<Arc<Engine>> {
    Engine::start_with(
        cfg.queue,
        move || {
            let b = load(&cfg)?;
            let (capacity, draft, k) = (b.s.capacity, b.s.draft().is_some(), b.block - 1);
            Ok((b, capacity, draft, k))
        },
        |mut b, rx| {
            while let Ok(job) = rx.recv() {
                if let Err(e) = run_job(&mut b, &job) {
                    let _ = job.tx.send(Event::Error(e.to_string()));
                }
            }
        },
    )
}

fn load(cfg: &Qwen4Config) -> Result<Backend> {
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let t = Instant::now();
    let w = Weights::load(&ctx, &cfg.dir, |_| {})?;
    eprintln!("astral: loaded {:.2} GB of Qwen4 weights in {:.1} s", w.bytes as f64 / 1e9, t.elapsed().as_secs_f64());
    let block = match &cfg.draft {
        Some(d) => {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("config.json"))?).map_err(|e| AstralError::Invalid(format!("draft config: {e}")))?;
            DraftSpec::from_value(&v)?.block
        }
        None => 1,
    };
    let capacity = cfg.ctx.next_multiple_of(w.spec.qsa.compress);
    let mut s = Session::new(&ctx, w, capacity, cfg.tmax, block)?;
    if let Some(d) = &cfg.draft {
        let bytes = s.attach_draft(d)?;
        eprintln!("astral: DFlash2 draft attached ({} MiB, block {block})", bytes >> 20);
    }
    // Q4-20: every graph shape captured before the first request (none without ASTRAL_Q4_GRAPH).
    let graphs = s.warm_graphs()?;
    if graphs > 0 {
        eprintln!("astral: {graphs} CUDA graphs captured");
    }
    // Warm-up, so that the first request finds every buffer (the verify snapshot too) allocated.
    let warm = [248045u32, 872, 198, 13048];
    let mut t = s.prefill_greedy(&warm)?;
    for _ in 0..4 {
        t = s.step_greedy(t)?;
    }
    s.reset()?;
    if s.draft().is_some() {
        let a = s.prefill_greedy(&warm)?;
        let mut step = vec![a];
        step.extend(s.propose(a, None)?);
        s.verify_greedy(&step)?;
        s.commit(0)?;
        s.reset()?;
    }
    // Q4-21 (ASTRAL_Q4_REUSE_CK=<tokens>, with REUSE): host checkpoints every so many prompt positions, a multiple of tmax so
    // that a prefill split at them takes the launches of an unsplit one.
    let every = match std::env::var("ASTRAL_Q4_REUSE_CK").ok() {
        None => 0,
        Some(v) => v.parse::<usize>().ok().filter(|&e| e % cfg.tmax == 0).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_CK={v}: a multiple of tmax {}", cfg.tmax)))?,
    };
    // Q4-21 (ASTRAL_Q4_REUSE_TAIL=<n>, with REUSE_CK; audit F5): also a host mark at each of the last n prompt ends.
    let tails = match std::env::var("ASTRAL_Q4_REUSE_TAIL").ok() {
        None => 0,
        Some(v) => v.parse::<usize>().ok().filter(|&n| n <= 8 && (n == 0 || every > 0)).ok_or_else(|| AstralError::Invalid(format!("ASTRAL_Q4_REUSE_TAIL={v}: 0..=8, with ASTRAL_Q4_REUSE_CK")))?,
    };
    let mut pc = std::env::var_os("ASTRAL_Q4_REUSE").is_some_and(|v| v == "1").then(|| PrefixCache::with_marks(every, cfg.tmax).with_tails(tails));
    if let Some(pc) = pc.as_mut()
        && every > 0
    {
        // Page-locked blocks for every mark a full context takes, allocated before the first request.
        let n = (s.capacity as usize - 1) / every + tails;
        pc.reserve(&mut s, n)?;
        s.reset()?;
        eprintln!("astral: {n} host checkpoint blocks reserved (every {every} positions, {tails} at prompt ends)");
    }
    Ok(Backend { s, block, pc })
}

/// What a request did, for its receipt.
#[derive(Default)]
struct Stats {
    mode: &'static str,
    prefill_ms: f64,
    decode_ms: f64,
    rounds: usize,
    accepted: usize,
    emitted: usize,
    /// The tokens sent, for the receipt (G3 compares them with the CLI).
    tokens: Vec<u32>,
    /// Q4-18: the prefix path ("continue", "rewind", "cold"; empty without reuse) and the prompt tokens it skipped.
    reuse: &'static str,
    reused: usize,
    /// Q4-21 (ASTRAL_Q4_REUSE_CK): the host checkpoints held after the request and their bytes.
    marks: (usize, usize),
}

fn run_job(b: &mut Backend, job: &Job) -> Result<()> {
    let end = |finish: &str, st: &Stats, committed: u64| {
        if let Some(trace) = &job.trace {
            trace.record(
                "request_end",
                json!({
                    "phase": "worker", "finish": finish, "committed_end": committed, "worker_enqueued_tokens": st.emitted,
                    "mode": st.mode, "prompt_tokens": job.prompt.len(), "prefill_ms": st.prefill_ms, "decode_ms": st.decode_ms,
                    "rounds": st.rounds, "accepted": st.accepted, "tokens": st.tokens, "reuse": st.reuse, "reused_tokens": st.reused, "marks": st.marks,
                }),
            );
        }
    };
    if job.prompt.is_empty() || job.max_tokens == 0 {
        end("length", &Stats::default(), 0);
        let _ = job.tx.send(Event::Done { finish: "length" });
        return Ok(());
    }
    if job.cancelled_in_queue() {
        return Ok(());
    }
    let mut st = Stats::default();
    let mut reset = false;
    let result = (|| {
        let start = match b.pc.as_mut() {
            Some(pc) => {
                let (n, how) = pc.begin(&mut b.s, &job.prompt)?;
                (st.reuse, st.reused) = (how, n);
                n
            }
            None => {
                b.s.reset()?;
                0
            }
        };
        reset = true;
        run_tokens(b, job, &mut st, start)
    })();
    if let Some(pc) = b.pc.as_mut() {
        match &result {
            Ok(f) if *f != "cancelled" => pc.finished(&b.s, &job.prompt, &st.tokens),
            _ => pc.forget(),
        }
        st.marks = pc.marks();
    }
    end(result.as_ref().ok().copied().unwrap_or("error"), &st, if reset { b.s.committed() } else { 0 });
    let finish = result?;
    if finish != "cancelled" {
        let _ = job.tx.send(Event::Done { finish });
    }
    Ok(())
}

/// Sends one token; Some(finish) when the request is over (a stop token, a cancel or the length).
fn emit(job: &Job, st: &mut Stats, t: u32) -> Option<&'static str> {
    if job.stop_ids.contains(&t) {
        return Some("stop");
    }
    if job.cancel.load(Ordering::Relaxed) || job.tx.send(Event::Token(t)).is_err() {
        return Some("cancelled");
    }
    st.emitted += 1;
    st.tokens.push(t);
    (st.emitted >= job.max_tokens).then_some("length")
}

fn run_tokens(b: &mut Backend, job: &Job, st: &mut Stats, start: usize) -> Result<&'static str> {
    let Backend { s, block, pc } = b;
    let block = *block as u64;
    let stop = || job.cancel.load(Ordering::Relaxed);
    let t0 = Instant::now();
    // Q4-21 (ASTRAL_Q4_REUSE_CK): a host checkpoint at each mark point, taken between the prefill's launches.
    let marks: Vec<usize> = pc.as_ref().map(|pc| pc.mark_points(start, job.prompt.len()).iter().map(|m| m - start).collect()).unwrap_or_default();
    let mut on_mark = |s: &mut Session, o: usize| match pc.as_mut() {
        Some(pc) => pc.mark(s, &job.prompt[..start + o]),
        None => Ok(()),
    };
    // Q4-18: the state already holds the prompt's first `start` tokens.
    let rest = &job.prompt[start..];
    let cap = u64::from(s.capacity);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    if let Some((temp, top_p, seed)) = job.sampling {
        st.mode = "plain-sampled";
        let Some(l) = s.prefill_until_marked(rest, &marks, stop, &mut on_mark)? else { return Ok("cancelled") };
        if let Some(pc) = pc.as_mut() {
            pc.prefilled(s, &job.prompt)?;
        }
        st.prefill_ms = ms(t0);
        let td = Instant::now();
        let mut t = sample(&l, temp, top_p, seed, s.committed());
        let mut fin = emit(job, st, t);
        while fin.is_none() {
            if s.committed() >= cap {
                fin = Some("length");
                break;
            }
            let l = s.step(t)?;
            t = sample(&l, temp, top_p, seed, s.committed());
            fin = emit(job, st, t);
        }
        st.decode_ms = ms(td);
        return Ok(fin.unwrap_or("length"));
    }
    let Some(mut t) = s.prefill_greedy_until_marked(rest, &marks, stop, &mut on_mark)? else { return Ok("cancelled") };
    if let Some(pc) = pc.as_mut() {
        pc.prefilled(s, &job.prompt)?;
    }
    st.prefill_ms = ms(t0);
    let td = Instant::now();
    let mut fin = emit(job, st, t);
    if job.use_draft && s.draft().is_some() {
        st.mode = "spec";
        while fin.is_none() {
            if s.committed() + block > cap {
                fin = Some("length");
                break;
            }
            let drafts = s.propose(t, None)?;
            let mut step = Vec::with_capacity(drafts.len() + 1);
            step.push(t);
            step.extend_from_slice(&drafts);
            let choice = s.verify_greedy(&step)?;
            let acc = drafts.iter().zip(&choice).take_while(|(d, c)| d == c).count();
            s.commit(acc)?;
            st.rounds += 1;
            st.accepted += acc;
            t = choice[acc];
            for &x in drafts[..acc].iter().chain(std::iter::once(&t)) {
                fin = emit(job, st, x);
                if fin.is_some() {
                    break;
                }
            }
        }
    } else {
        st.mode = "plain";
        while fin.is_none() {
            if s.committed() >= cap {
                fin = Some("length");
                break;
            }
            t = s.step_greedy(t)?;
            fin = emit(job, st, t);
        }
    }
    st.decode_ms = ms(td);
    Ok(fin.unwrap_or("length"))
}

/// A uniform draw in [0, 1) from the seed and the position (SplitMix64).
fn unit(seed: u64, pos: u64) -> f64 {
    let mut z = (seed ^ pos.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// The first of `ids` at which the running sum of `w` passes `target` (the last one if none does).
fn pick(ids: impl Iterator<Item = usize>, w: &[f64], target: f64) -> u32 {
    let mut last = 0;
    let mut c = 0.0;
    for i in ids {
        c += w[i];
        last = i;
        if target < c {
            break;
        }
    }
    last as u32
}

/// The token at `pos`, drawn from `logits` at temperature `temp` among the smallest set of the most likely
/// tokens (ties by id) whose probability reaches `top_p`. It depends only on the logits, the seed and the position.
fn sample(logits: &[f32], temp: f32, top_p: f32, seed: u64, pos: u64) -> u32 {
    let m = logits.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        return 0;
    }
    let inv = 1.0 / f64::from(temp);
    let w: Vec<f64> = logits.iter().map(|&x| if x.is_finite() { ((f64::from(x) - f64::from(m)) * inv).exp() } else { 0.0 }).collect();
    let u = unit(seed, pos);
    if top_p >= 1.0 {
        let total: f64 = w.iter().sum();
        return pick((0..w.len()).filter(|&i| w[i] > 0.0), &w, u * total);
    }
    let goal = f64::from(top_p) * w.iter().sum::<f64>();
    let by = |a: &usize, b: &usize| w[*b].total_cmp(&w[*a]).then(a.cmp(b));
    let mut ids: Vec<usize> = (0..w.len()).filter(|&i| w[i] > 0.0).collect();
    // Most of the mass sits in a few tokens: order the head first, everything only when it falls short.
    let mut head = 1024.min(ids.len());
    loop {
        if head < ids.len() {
            ids.select_nth_unstable_by(head, by);
        }
        ids[..head].sort_unstable_by(by);
        let mut acc = 0.0;
        let k = ids[..head].iter().position(|&i| {
            acc += w[i];
            acc >= goal
        });
        if let Some(k) = k {
            let mass: f64 = ids[..=k].iter().map(|&i| w[i]).sum();
            return pick(ids[..=k].iter().copied(), &w, u * mass);
        }
        if head == ids.len() {
            return pick(ids.iter().copied(), &w, u * acc);
        }
        head = ids.len();
    }
}

#[cfg(test)]
mod tests {
    use super::{sample, unit};

    #[test]
    fn draws_are_fixed_by_seed_and_position() {
        let l: Vec<f32> = (0..2000).map(|i| ((i * 7919) % 113) as f32 / 10.0).collect();
        for pos in [0u64, 1, 77, 1 << 40] {
            assert_eq!(sample(&l, 0.8, 0.9, 5, pos), sample(&l, 0.8, 0.9, 5, pos));
        }
        let a: Vec<u32> = (0..64).map(|p| sample(&l, 1.0, 1.0, 5, p)).collect();
        let b: Vec<u32> = (0..64).map(|p| sample(&l, 1.0, 1.0, 6, p)).collect();
        assert_ne!(a, b);
        assert!((0..10_000).map(|p| unit(3, p)).all(|u| (0.0..1.0).contains(&u)));
    }

    #[test]
    fn top_p_keeps_the_smallest_likely_set() {
        // p(3) = 0.731 and p(9) = 0.269 at temperature 1; the other 4094 tokens hold about 1e-11 together.
        let mut l = vec![-20.0f32; 4096];
        l[3] = 6.0;
        l[9] = 5.0;
        assert!((0..500).all(|p| sample(&l, 1.0, 0.7, 1, p) == 3));
        let picks: Vec<u32> = (0..500).map(|p| sample(&l, 1.0, 0.9, 1, p)).collect();
        assert!(picks.contains(&3) && picks.contains(&9) && picks.iter().all(|&t| t == 3 || t == 9));
        // At temperature 3 the rest holds about 0.29: top_p 1 gives other tokens too.
        let picks: Vec<u32> = (0..2000).map(|p| sample(&l, 3.0, 1.0, 1, p)).collect();
        assert!(picks.iter().any(|&t| t != 3 && t != 9));
    }

    #[test]
    fn non_finite_logits_are_never_drawn() {
        let mut l = vec![f32::NEG_INFINITY; 300];
        l[7] = 1.0;
        l[8] = f32::NAN;
        assert!((0..100).all(|p| sample(&l, 1.5, 1.0, 2, p) == 7));
        assert!((0..100).all(|p| sample(&l, 1.5, 0.5, 2, p) == 7));
    }
}
