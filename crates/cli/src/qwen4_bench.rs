// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Qwen4: phases, turns and speculative decoding on the clock.

use super::*;

/// `qwen4-prof <dir> <out> [--capacity n] [--tmax n] [--append n] [--decode n] [--verify 1,2,4,8] [--steps <ids|@file>] [--force <json>] [--reps r] [--gap-ms g] [--loop <dir> [--passes T] | --draft <dir>] <ids...|@file>`:
/// LQ-P00, one session's phases laid out for a profiler's timeline (`nsys profile --trace=cuda`), P0, tmax 128 (`--tmax`
/// sets the prefill launch size): `prefill` (the prompt in launches of tmax; with `--append n` all but its last n tokens, which
/// an `append` phase then prefills onto that context), `decode` (`--decode` greedy steps, default 32, at least 1), one
/// `verify_k` per width k (`--reps` speculative steps of k rows at the boundary, each rolled back; default widths
/// 1,2,4,8, 8 reps) and `commit` (`--reps` steps of the widest k, each committed at j = k / 2: restore and replay
/// unless every row is kept). Before each phase the device stays idle for `--gap-ms` (default 300), so a timeline
/// splits at the gaps. The drafts are the decoded tokens again: their content only steers routing, every row is
/// computed in full. With `--draft <dir>` (trunk only) the DFlash2 draft is attached before the prompt (so every launch
/// copies its taps and every commit feeds its context) and a `propose` phase (`--reps` proposals at the boundary) comes
/// after `decode`. A `warm` phase (one verify of the widest k, rolled back) comes before `verify_1`: the first
/// speculative step allocates the snapshot buffers. Writes `<out>.json`: the phases in order (name, rows per launch, launches, tokens, wall ms),
/// the memory marks and the host's resident set (VmHWM / VmRSS).
/// L0a: `ASTRAL_PROF_PHASES=decode,verify_8,..` runs the named phases inside `cuProfilerStart` / `cuProfilerStop`, for a
/// profiler whose capture starts off (`ncu --profile-from-start off`, `nsys --capture-range=cudaProfilerApi`); a verify
/// width's range starts after its first repetition. With `ASTRAL_Q4_ROUTE_LOG=1` each verify phase reports the distinct
/// routed experts of its last launch per visit (`experts`; the log's copies add graph nodes, so time without it), and with
/// `ASTRAL_PROF_ROUTE_IDS=1` the decode phase reports each step's routed ids per visit (`route_ids`).
/// `--steps`: every speculative step takes these tokens (repeated as needed) instead of the anchor and the decoded ones, so that
/// a width can be timed with as many distinct experts as rows of several conversations route to. `--force`: last, `--reps`
/// verifies of each `{"name", "rows", "ids": [[..] per visit]}` of the file with these routed experts in place of the router's
/// ([`Session::force_routes`]; the replacing copies are in the time: compare with a case of the session's own ids).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4Prof {
    pub dir: String,
    pub out: String,
    pub capacity: u32,
    pub decode: usize,
    pub reps: usize,
    pub gap_ms: u64,
    pub tmax: usize,
    pub append: usize,
    pub widths: Vec<usize>,
    pub loop_dir: Option<String>,
    pub passes: Option<u32>,
    pub draft_dir: Option<String>,
    pub steps_arg: Option<String>,
    pub force: Option<String>,
    pub id_args: Vec<String>,
}

pub(super) fn parse_qwen4_prof_args(a: &[String]) -> std::result::Result<ParsedQwen4Prof, CliError> {
    let bad = |m: String| usage_err("qwen4-prof", format!("qwen4-prof: {m}"));
    let mut pos = Vec::<String>::new();
    let (mut capacity, mut decode, mut reps, mut gap_ms) = (0u32, 32usize, 8usize, 300u64);
    let (mut tmax, mut append) = (128usize, 0usize);
    let mut widths = vec![1usize, 2, 4, 8];
    let (mut loop_dir, mut passes, mut draft_dir) = (None::<String>, None::<u32>, None::<String>);
    let (mut steps_arg, mut force) = (None::<String>, None::<String>);

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--capacity") => {
                let v = p.take_value("--capacity").map_err(bad)?;
                capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?;
            }
            args::Arg::Option("--steps") => steps_arg = Some(p.take_value("--steps").map_err(bad)?.to_string()),
            args::Arg::Option("--force") => force = Some(p.take_value("--force").map_err(bad)?.to_string()),
            args::Arg::Option("--decode") => {
                let v = p.take_value("--decode").map_err(bad)?;
                decode = v.parse().ok().filter(|&d| d > 0).ok_or_else(|| bad(format!("decode {v} (at least 1)")))?;
            }
            args::Arg::Option("--tmax") => {
                let v = p.take_value("--tmax").map_err(bad)?;
                tmax = v.parse().ok().filter(|&t| t > 0).ok_or_else(|| bad(format!("tmax {v}")))?;
            }
            args::Arg::Option("--append") => {
                let v = p.take_value("--append").map_err(bad)?;
                append = v.parse().map_err(|_| bad(format!("append {v}")))?;
            }
            args::Arg::Option("--reps") => {
                let v = p.take_value("--reps").map_err(bad)?;
                reps = v.parse().ok().filter(|&r| r > 0).ok_or_else(|| bad(format!("reps {v}")))?;
            }
            args::Arg::Option("--gap-ms") => {
                let v = p.take_value("--gap-ms").map_err(bad)?;
                gap_ms = v.parse().map_err(|_| bad(format!("gap {v}")))?;
            }
            args::Arg::Option("--verify") => {
                let v = p.take_value("--verify").map_err(bad)?;
                widths = v.split(',').map(|x| x.parse().ok().filter(|k| (1..=16).contains(k)).ok_or_else(|| bad(format!("verify width {x} (1..=16)")))).collect::<std::result::Result<Vec<_>, _>>()?;
            }
            args::Arg::Option("--loop") => loop_dir = Some(p.take_value("--loop").map_err(bad)?.to_string()),
            args::Arg::Option("--passes") => {
                let v = p.take_value("--passes").map_err(bad)?;
                passes = Some(v.parse().ok().filter(|&n: &u32| n > 0).ok_or_else(|| bad(format!("passes {v} (must be >= 1)")))?);
            }
            args::Arg::Option("--draft") => draft_dir = Some(p.take_value("--draft").map_err(bad)?.to_string()),
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-prof").expect("qwen4-prof registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_arity(&pos_refs, 3, None, spec.usage).map_err(bad)?;
    if passes.is_some() && loop_dir.is_none() {
        return Err(bad("--passes needs --loop".into()));
    }
    if draft_dir.is_some() && loop_dir.is_some() {
        return Err(bad("--draft needs the trunk plan (no --loop)".into()));
    }
    let mut it = pos.into_iter();
    let dir = it.next().expect("arity checked");
    let out = it.next().expect("arity checked");
    let id_args: Vec<String> = it.collect();
    Ok(ParsedQwen4Prof { dir, out, capacity, decode, reps, gap_ms, tmax, append, widths, loop_dir, passes, draft_dir, steps_arg, force, id_args })
}

pub(super) fn cmd_qwen4_prof(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_prof(parse_qwen4_prof_args(a)?)?)
}

fn run_qwen4_prof(parsed: ParsedQwen4Prof) -> Result<bool> {
    use astral_model::qwen4::session::{LoopWeights, Session, Weights};
    use serde_json::json;
    use std::time::Instant;
    let (dir, out) = (parsed.dir.as_str(), parsed.out.as_str());
    let ParsedQwen4Prof { capacity, decode, reps, gap_ms, tmax, append, widths, loop_dir, passes, draft_dir, steps_arg, force, .. } = parsed;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-prof: {m}"));
    let greedy_verify = match astral_core::settings::var("ASTRAL_PROF_VERIFY").as_deref() {
        Err(_) | Ok("logits") => false,
        Ok("greedy") => true,
        Ok(v) => return Err(bad(format!("ASTRAL_PROF_VERIFY={v}: logits or greedy"))),
    };
    let steps = steps_arg.as_ref().map(|v| read_ids(std::slice::from_ref(v))).transpose()?;
    let ids = read_ids(&parsed.id_args)?;
    if append >= ids.len() {
        return Err(bad(format!("append {append} of a {}-token prompt", ids.len())));
    }
    let marked: Vec<String> = astral_core::settings::var("ASTRAL_PROF_PHASES").map(|v| v.split(',').map(str::to_owned).collect()).unwrap_or_default();
    let kmax = widths.iter().copied().max().unwrap_or(1);
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let range = |name: &str, on: bool| -> Result<()> {
        if marked.iter().any(|m| m == name) {
            ctx.profiler(on)
        } else {
            Ok(())
        }
    };
    let mut marks = vec![("context", ctx.mem_info()?)];
    let t0 = Instant::now();
    let w = Weights::load(&ctx, std::path::Path::new(dir), |l| eprintln!("qwen4-prof: layer {l} loaded ({:.0} s)", t0.elapsed().as_secs_f64()))?;
    let weight_bytes = w.bytes as u64;
    marks.push(("weights", ctx.mem_info()?));
    let c = w.spec.qsa.compress;
    let need = (ids.len() + decode + reps * kmax + kmax + 2) as u32;
    let cap = capacity.max(need).next_multiple_of(c);
    let (mut sess, loop_info) = match &loop_dir {
        None => (Session::new(&ctx, w, cap, tmax, kmax)?, serde_json::Value::Null),
        Some(d) => {
            let lr = astral_model::qwen4::loop_ref::LoopRef::open(d)?;
            let t = passes.unwrap_or(lr.cfg.num_passes);
            let lw = LoopWeights::upload(&ctx, &lr, t)?;
            let s = Session::new_looped(&ctx, w, lw, cap, tmax, kmax, astral_model::qwen4::memory::INDEXER_SCORE_BYTES)?;
            (s, json!({"dir": d, "passes": t, "core": [lr.cfg.core.start, lr.cfg.core.end], "mixer_layers": lr.cfg.mixer_layers}))
        }
    };
    marks.push(("session", ctx.mem_info()?));
    let draft_info = match &draft_dir {
        Some(d) => {
            let bytes = sess.attach_draft(std::path::Path::new(d))?;
            marks.push(("draft", ctx.mem_info()?));
            json!({"dir": d, "bytes": bytes, "block": sess.draft().map(|x| x.spec.block)})
        }
        None => serde_json::Value::Null,
    };
    let load_s = t0.elapsed().as_secs_f64();
    let v = sess.w.spec.vocab as usize;
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32;
    let gap = || std::thread::sleep(std::time::Duration::from_millis(gap_ms));
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let mut phases = Vec::new();
    let split = ids.len() - append;
    gap();
    range("prefill", true)?;
    let t = Instant::now();
    let mut l = sess.prefill(&ids[..split])?;
    phases.push(json!({"name": "prefill", "rows": split.min(tmax), "launches": split.div_ceil(tmax), "tokens": split, "wall_ms": ms(t)}));
    range("prefill", false)?;
    if append > 0 {
        gap();
        range("append", true)?;
        let t = Instant::now();
        l = sess.prefill(&ids[split..])?;
        phases.push(json!({"name": "append", "rows": append.min(tmax), "launches": append.div_ceil(tmax), "tokens": append, "context": split, "wall_ms": ms(t)}));
        range("append", false)?;
    }
    let mut g = Vec::with_capacity(decode);
    gap();
    range("decode", true)?;
    let t = Instant::now();
    let want_ids = astral_core::settings::var("ASTRAL_PROF_ROUTE_IDS").as_deref() == Ok("1");
    let mut route_ids = Vec::new();
    for _ in 0..decode {
        let next = argmax(&l);
        g.push(next);
        l = sess.step(next)?;
        if want_ids {
            route_ids.extend(sess.route_ids(1)?);
        }
    }
    phases.push(json!({"name": "decode", "rows": 1, "launches": decode, "tokens": decode, "wall_ms": ms(t)}));
    if !route_ids.is_empty() {
        phases.last_mut().expect("just pushed")["route_ids"] = json!(route_ids);
    }
    range("decode", false)?;
    let step_of = |a: u32, k: usize| -> Vec<u32> {
        match &steps {
            Some(s) => s.iter().copied().cycle().take(k).collect(),
            None => std::iter::once(a).chain(g.iter().copied().cycle().take(k - 1)).collect(),
        }
    };
    let anchor = argmax(&l);
    if let Some(nd) = sess.draft().map(|d| d.spec.block - 1) {
        gap();
        range("propose", true)?;
        let t = Instant::now();
        for _ in 0..reps {
            sess.propose(anchor, None)?;
        }
        phases.push(json!({"name": "propose", "rows": nd, "launches": reps, "tokens": nd * reps, "wall_ms": ms(t)}));
        range("propose", false)?;
    }
    gap();
    let t = Instant::now();
    sess.verify(&step_of(anchor, kmax))?;
    sess.rollback()?;
    phases.push(json!({"name": "warm", "rows": kmax, "launches": 1, "tokens": kmax, "wall_ms": ms(t)}));
    for &k in &widths {
        let toks = step_of(anchor, k);
        let name = format!("verify_{k}");
        gap();
        let t = Instant::now();
        let mut first = 0.0;
        for r in 0..reps {
            // The profiler range starts after the first repetition (the width's graph is captured then).
            if r == usize::from(reps > 1) {
                range(&name, true)?;
            }
            // L1 (v3.0.428): ASTRAL_PROF_VERIFY=greedy times the HTTP path's verify (each row's argmax on the GPU) instead
            // of the full logits copied to the host.
            if greedy_verify {
                sess.verify_greedy(&toks)?;
            } else {
                sess.verify(&toks)?;
            }
            sess.rollback()?;
            if r == 0 {
                first = ms(t);
            }
        }
        let wall = ms(t);
        phases.push(json!({"name": name, "rows": k, "launches": reps, "tokens": k * reps, "wall_ms": wall, "first_rep_wall_ms": first,
                           "steady_wall_ms": wall - first, "steady_reps": reps - 1,
                           "timing_scope": if greedy_verify { "verify_greedy_plus_rollback" } else { "verify_full_logits_plus_rollback" }}));
        range(&name, false)?;
        // L0 (ASTRAL_Q4_ROUTE_LOG=1): the distinct routed experts of the width's last verify, per visit.
        if let Some(d) = sess.route_distinct(k)? {
            phases.last_mut().expect("just pushed")["experts"] = json!({"sum": d.iter().sum::<usize>(), "per_visit": d});
        }
    }
    let j = kmax / 2;
    let replay = j + 1 < kmax;
    let mut a = anchor;
    gap();
    range("commit", true)?;
    let t = Instant::now();
    for _ in 0..reps {
        let rows = sess.verify(&step_of(a, kmax))?;
        sess.commit(j)?;
        a = argmax(&rows[j * v..(j + 1) * v]);
    }
    phases.push(json!({"name": "commit", "rows": kmax, "kept": j + 1, "launches": reps * (1 + usize::from(replay)), "tokens": reps * (kmax + if replay { j + 1 } else { 0 }), "wall_ms": ms(t)}));
    range("commit", false)?;
    if let Some(f) = &force {
        let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(f)?).map_err(|e| bad(format!("{f}: {e}")))?;
        for c in &cases {
            let ids: Vec<Vec<i32>> = serde_json::from_value(c["ids"].clone()).map_err(|e| bad(format!("{f}: ids: {e}")))?;
            let k = c["rows"].as_u64().filter(|k| (1..=kmax as u64).contains(k)).ok_or_else(|| bad(format!("{f}: rows (1..={kmax})")))? as usize;
            sess.force_routes(&ids)?;
            let toks = step_of(a, k);
            let mut t = Instant::now();
            for r in 0..=reps {
                sess.verify_greedy(&toks)?;
                sess.rollback()?;
                if r == 0 {
                    t = Instant::now();
                }
            }
            phases.push(json!({"name": c["name"], "rows": k, "steady_wall_ms": ms(t), "steady_reps": reps, "timing_scope": "forced_routes_verify_greedy_plus_rollback"}));
        }
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |key: &str| status.lines().find(|x| x.starts_with(key)).and_then(|x| x.split_whitespace().nth(1)).and_then(|x| x.parse::<u64>().ok());
    marks.push(("end", ctx.mem_info()?));
    let (mem, ledger_ok) = qwen4_memory(&marks, &sess, weight_bytes, tmax)?;
    let report = json!({"dir": dir, "prompt_tokens": ids.len(), "capacity": cap, "tmax": tmax, "append": append, "lmax": kmax, "gap_ms": gap_ms, "reps": reps,
                        "loop": loop_info, "draft": draft_info, "gemv_shared": sess.gemv_shared(), "commit_mode": format!("{:?}", sess.commit_mode()), "visits": sess.plan().visits.len(), "plan_fingerprint": format!("{:016x}", sess.plan().fingerprint()),
                        "snapshot_bytes": sess.snapshot_bytes(), "phases": phases, "decoded": g, "memory": mem, "load_seconds": load_s,
                        "host_rss_kb": {"peak": kb("VmHWM:"), "now": kb("VmRSS:")}});
    std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
    if !ledger_ok {
        return Err(bad("the state ledger differs from the session's buffers (see the json)".into()));
    }
    // L1 (v3.0.428): the decode phase by name (with --append the second phase is the append).
    match phases.iter().find(|p| p["name"] == "decode").and_then(|p| p["wall_ms"].as_f64()) {
        Some(w) => eprintln!("qwen4-prof: {} phases, decode {:.2} ms/token", phases.len(), w / decode as f64),
        None => eprintln!("qwen4-prof: {} phases", phases.len()),
    }
    Ok(true)
}

/// `qwen4-spec <dir> <draft dir | mtp | none> <out> [--capacity n] [--tmax n] [--n N] [--sweep first] [--depth a,b] [--hnorm global,stream] [--rotate r] [--fresh-check i,j] <ids...|@file>`: Q4-13,
/// greedy speculative decoding with the RadixArk DFlash2 draft on the GPU session (P0, eager, tmax
/// 128 unless `--tmax` sets the prefill launch size, launches of at most one draft block). Default: the prompt is decoded twice from a reset
/// session, first plainly (N greedy tokens, no draft attached), then with the draft: each round
/// proposes `block - 1` drafts after the anchor, verifies anchor + drafts in one launch, keeps the
/// longest prefix the target's argmax agrees with plus the bonus token, and commits. `--sweep first`
/// (`ids` a whole token stream): with the draft attached, `ids[..first]` is prefilled and every
/// position `a` in `first..=len - block` gets the draft's proposal for anchor `ids[a]` on the
/// context `ids[..a]` (one-token steps in between), with each draft row's candidates, logits and
/// selector scores (recomputed in f64 from the GPU's gate): what `qwen4-draft-ab` does on the CPU.
/// Q4-13M: `draft dir` `mtp` drafts with the checkpoint's own MTP block instead (no `--sweep`). The MTP block loads
/// once; the speculative decoding then runs once per (hidden norm, depth) of `--hnorm global,stream` (default
/// global) x `--depth 1,2,..` (drafts per round, default 3), each from a reset session, in that order rotated left
/// by `--rotate r`, into `spec_runs`. `--fresh-check i,j,..`: at those rounds of each run the draft logits are kept,
/// and after the run a reset session prefills the round's committed context and proposes again; `fresh_check`
/// reports whether the anchor and drafts are equal and the logits bit for bit (the incremental MTP state against a
/// fresh one).
/// Q4-17 / XB-01: `draft dir` `none` runs only the plain decoding (no draft, lmax 1, no `--sweep` or MTP options); its
/// report holds the id count instead of the ids.
/// Writes `<out>.json`.
/// `qwen4-turns <dir> <draft dir | none> <out> --turns a,b,.. [--chain] [--capacity n] [--tmax n] [--n N] <ids...|@file>`: Q4-18,
/// one session reused across turns ([`astral_model::qwen4::session::PrefixCache`]) against a cold one. Turn i's prompt is
/// the ids' first `a_i` tokens, or with `--chain` the previous turn's prompt, what it generated and the ids
/// `a_{i-1}..a_i`. Each turn generates at least N tokens greedily (speculative rounds with a draft). The reused pass runs
/// first. Then per turn, from a reset session: P0, the launches that built the reused state replayed (the logits after
/// the prompt must equal the reused ones bit for bit), and P1, a cold prefill of the whole prompt (the KL of its first
/// logits row against the reused one, and the generated tokens). Writes `<out>.json`: per turn the path, the skipped
/// tokens, the replay check, prefill and decode ms of both passes, their first N tokens and how many of them agree.
/// `--score` (Q4-18 P1): each reused turn's new text is also scored (NLL, argmax, sampled KL) after the reused prefix, a cold
/// one, a cold one split elsewhere and a cold one prefilled through the P0 kernels (the other accepted numerics); the
/// session then has lmax = tmax.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4Turns {
    pub dir: String,
    pub draft_dir: String,
    pub out: String,
    pub capacity: u32,
    pub n: usize,
    pub tmax: usize,
    pub chain: bool,
    pub score: bool,
    pub turns: Vec<usize>,
    pub id_args: Vec<String>,
}

pub(super) fn parse_qwen4_turns_args(a: &[String]) -> std::result::Result<ParsedQwen4Turns, CliError> {
    let bad = |m: String| usage_err("qwen4-turns", format!("qwen4-turns: {m}"));
    let mut pos = Vec::<String>::new();
    let (mut capacity, mut n, mut tmax, mut chain, mut score, mut turns) = (0u32, 128usize, 128usize, false, false, Vec::<usize>::new());

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--chain") => {
                p.expect_no_value("--chain").map_err(bad)?;
                chain = true;
            }
            args::Arg::Option("--score") => {
                p.expect_no_value("--score").map_err(bad)?;
                score = true;
            }
            args::Arg::Option("--capacity") => {
                let v = p.take_value("--capacity").map_err(bad)?;
                capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?;
            }
            args::Arg::Option("--n") => {
                let v = p.take_value("--n").map_err(bad)?;
                n = v.parse().ok().filter(|&x: &usize| x > 0).ok_or_else(|| bad(format!("n {v}")))?;
            }
            args::Arg::Option("--tmax") => {
                let v = p.take_value("--tmax").map_err(bad)?;
                tmax = v.parse().ok().filter(|t| (1..=8192).contains(t)).ok_or_else(|| bad(format!("tmax {v} (1..=8192)")))?;
            }
            args::Arg::Option("--turns") => {
                let v = p.take_value("--turns").map_err(bad)?;
                turns = v.split(',').map(|x| x.parse::<usize>().ok().filter(|&t| t > 0)).collect::<Option<Vec<_>>>().ok_or_else(|| bad(format!("turns {v}")))?;
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-turns").expect("qwen4-turns registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_arity(&pos_refs, 4, None, spec.usage).map_err(bad)?;
    if turns.is_empty() || turns.windows(2).any(|w| w[0] >= w[1]) {
        return Err(bad("--turns is required and must be strictly rising".into()));
    }
    let mut it = pos.into_iter();
    let dir = it.next().expect("arity checked");
    let draft_dir = it.next().expect("arity checked");
    let out = it.next().expect("arity checked");
    let id_args: Vec<String> = it.collect();
    Ok(ParsedQwen4Turns { dir, draft_dir, out, capacity, n, tmax, chain, score, turns, id_args })
}

pub(super) fn cmd_qwen4_turns(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_turns(parse_qwen4_turns_args(a)?)?)
}

fn run_qwen4_turns(parsed: ParsedQwen4Turns) -> Result<bool> {
    use astral_model::qwen4::draft_ref::DraftSpec;
    use astral_model::qwen4::session::{PrefixCache, Session, Weights};
    use serde_json::json;
    use std::time::Instant;
    let (dir, draft_dir, out) = (parsed.dir.as_str(), parsed.draft_dir.as_str(), parsed.out.as_str());
    let ParsedQwen4Turns { capacity, n, tmax, chain, score, turns, .. } = parsed;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-turns: {m}"));
    let ids = read_ids(&parsed.id_args)?;
    if turns.last().is_some_and(|&l| l > ids.len()) {
        return Err(bad(format!("--turns must rise and end at most at {} ids", ids.len())));
    }
    let none = draft_dir == "none";
    let block = if none {
        1
    } else {
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(std::path::Path::new(draft_dir).join("config.json"))?).map_err(|e| bad(format!("draft config: {e}")))?;
        DraftSpec::from_value(&cfg)?.block
    };
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let w = Weights::load(&ctx, std::path::Path::new(dir), |_| {})?;
    let longest = turns.last().copied().unwrap_or(0) + if chain { turns.len() * (n + block) } else { 0 };
    let cap = capacity.max((longest + n + 2 * block + 1) as u32).next_multiple_of(w.spec.qsa.compress);
    // --score: the new text of a reused turn is scored in launches of tmax, so every position of a launch needs its logits.
    let mut sess = Session::new(&ctx, w, cap, tmax, if score { tmax.max(block) } else { block })?;
    if !none {
        sess.attach_draft(std::path::Path::new(draft_dir))?;
    }
    // The launches that built a state, replayed from a reset for the P0 check.
    #[derive(Clone)]
    enum Op {
        Prefill(Vec<u32>),
        Verify(Vec<u32>, usize),
        Step(u32),
    }
    // At least n greedy tokens after a prefill whose choice is `t` (speculative rounds with a draft), logged to `ops`.
    let generate = |sess: &mut Session, mut t: u32, ops: &mut Vec<Op>| -> Result<Vec<u32>> {
        let mut toks = vec![t];
        while toks.len() < n {
            if none {
                ops.push(Op::Step(t));
                t = sess.step_greedy(t)?;
                toks.push(t);
                continue;
            }
            let drafts = sess.propose(t, None)?;
            let mut step = vec![t];
            step.extend_from_slice(&drafts);
            let choice = sess.verify_greedy(&step)?;
            let acc = drafts.iter().zip(&choice).take_while(|(d, c)| d == c).count();
            sess.commit(acc)?;
            ops.push(Op::Verify(step, acc));
            toks.extend_from_slice(&drafts[..acc]);
            t = choice[acc];
            toks.push(t);
        }
        Ok(toks)
    };
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32;
    // KL(p || q) of two logits rows, in nats.
    let kl = |p: &[f32], q: &[f32]| -> f64 {
        let lse = |l: &[f32]| {
            let m = l.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x)) as f64;
            m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
        };
        let (lp, lq) = (lse(p), lse(q));
        let mut s = 0.0;
        for (&a, &b) in p.iter().zip(q) {
            let la = a as f64 - lp;
            s += la.exp() * (la - (b as f64 - lq));
        }
        s
    };
    // Warm-up, so that neither pass pays for first-use allocations.
    let a = sess.prefill_greedy(&ids[..ids.len().min(16)])?;
    generate(&mut sess, a, &mut Vec::new())?;
    sess.reset()?;
    let mut pc = PrefixCache::default();
    let (mut prompts, mut reused, mut prev, mut prev_len) = (Vec::new(), Vec::new(), Vec::<u32>::new(), 0usize);
    let (mut lineage, mut ck_lineage, mut lineages) = (Vec::<Op>::new(), Vec::<Op>::new(), Vec::new());
    for &a in &turns {
        let prompt = if chain && !prev.is_empty() {
            let mut p = prev.clone();
            p.extend_from_slice(&ids[prev_len..a]);
            p
        } else {
            ids[..a].to_vec()
        };
        let tp = Instant::now();
        let (start, how) = pc.begin(&mut sess, &prompt, 0)?;
        match how {
            "cold" => lineage.clear(),
            "rewind" => lineage.clone_from(&ck_lineage),
            _ => {}
        }
        let logits = sess.prefill(&prompt[start..])?;
        lineage.push(Op::Prefill(prompt[start..].to_vec()));
        pc.prefilled(&mut sess, &prompt)?;
        let pre = ms(tp);
        ck_lineage.clone_from(&lineage);
        lineages.push(lineage.clone());
        let td = Instant::now();
        let toks = generate(&mut sess, argmax(&logits), &mut lineage)?;
        let dec = ms(td);
        pc.finished(&sess, &prompt, &toks);
        prev = prompt.clone();
        prev.extend_from_slice(&toks);
        prev_len = a;
        reused.push((how, start, pre, dec, toks, logits));
        prompts.push(prompt);
    }
    let mut rows = Vec::new();
    for ((prompt, (how, start, rpre, rdec, rt, rl)), ops) in prompts.iter().zip(&reused).zip(&lineages) {
        // P0: the reused state's launches replayed from a reset give the same logits, bit for bit.
        sess.reset()?;
        let mut last = Vec::new();
        for op in ops {
            match op {
                Op::Prefill(v) => last = sess.prefill(v)?,
                Op::Verify(v, acc) => {
                    sess.verify_greedy(v)?;
                    sess.commit(*acc)?;
                }
                Op::Step(t) => {
                    sess.step_greedy(*t)?;
                }
            }
        }
        let replay_bitwise = last.len() == rl.len() && last.iter().zip(rl).all(|(x, y)| x.to_bits() == y.to_bits());
        // P1: a cold prefill of the whole prompt.
        sess.reset()?;
        let tp = Instant::now();
        let cl = sess.prefill(prompt)?;
        let pre = ms(tp);
        let td = Instant::now();
        let toks = generate(&mut sess, argmax(&cl), &mut Vec::new())?;
        let dec = ms(td);
        let m = n.min(rt.len()).min(toks.len());
        let same = rt[..m].iter().zip(&toks[..m]).take_while(|(x, y)| x == y).count();
        let first_kl = kl(&cl, rl);
        eprintln!(
            "qwen4-turns: prompt {} ({how}, {start} skipped): prefill {rpre:.0} ms vs cold {pre:.0} ms; replay bitwise {replay_bitwise}; first KL {first_kl:.2e}; {same} of {m} tokens agree",
            prompt.len()
        );
        let mut row = json!({"prompt": prompt.len(), "path": how, "skipped": start, "replay_bitwise": replay_bitwise, "replay_launches": ops.len(), "first_kl": first_kl,
                         "first_equal": rt[0] == toks[0], "common_prefix": same, "equal": same == m,
                         "reuse": {"prefill_ms": rpre, "decode_ms": rdec, "generated": rt.len(), "tokens": &rt[..m]},
                         "cold": {"prefill_ms": pre, "decode_ms": dec, "generated": toks.len(), "tokens": &toks[..m]}});
        // --score (Q4-18 P1): the turn's new text prompt[start..] scored after three prefixes: the reused state (its launches
        // replayed but the last prefill), a cold prefill of prompt[..start] and, as the noise floor, the same cold prefix
        // split OFF tokens before its end (other launch boundaries, so other P1 arithmetic). Per position the NLL and the
        // argmax; every 64th position's logits kept for the KL against the cold ones.
        const SCORE_OFF: usize = 777;
        if score && *start > SCORE_OFF && prompt.len() > *start + 1 {
            let tail = &prompt[*start..];
            type ScoreRun = (Vec<f64>, Vec<u32>, Vec<Vec<f32>>);
            let run = |sess: &mut Session, prefix: &dyn Fn(&mut Session) -> Result<()>| -> Result<ScoreRun> {
                sess.reset()?;
                prefix(sess)?;
                let (mut nll, mut am, mut kept) = (Vec::new(), Vec::new(), Vec::new());
                sess.score(tail, 1, |k, l| {
                    nll.push(token_nll(l, tail[k]).ok_or_else(|| bad(format!("non-finite logits at new-text position {k}")))?);
                    am.push(argmax(l));
                    if k % 64 == 1 {
                        kept.push(l.to_vec());
                    }
                    Ok(())
                })?;
                Ok((nll, am, kept))
            };
            let last_prefill = ops.len() - 1;
            let a = run(&mut sess, &|s: &mut Session| {
                for op in &ops[..last_prefill] {
                    match op {
                        Op::Prefill(v) => {
                            s.prefill(v)?;
                        }
                        Op::Verify(v, acc) => {
                            s.verify_greedy(v)?;
                            s.commit(*acc)?;
                        }
                        Op::Step(t) => {
                            s.step_greedy(*t)?;
                        }
                    }
                }
                Ok(())
            })?;
            let b = run(&mut sess, &|s: &mut Session| s.prefill(&prompt[..*start]).map(|_| ()))?;
            let c = run(&mut sess, &|s: &mut Session| {
                s.prefill(&prompt[..*start - SCORE_OFF])?;
                s.prefill(&prompt[*start - SCORE_OFF..*start]).map(|_| ())
            })?;
            // The other accepted numerics: the cold prefix through the P0 kernels (decode's arithmetic), the text still P1.
            let p1 = sess.p1_prefill();
            let (pd, pm) = (matches!(p1, "dense" | "all"), matches!(p1, "moe" | "all"));
            let p0 = run(&mut sess, &|s: &mut Session| {
                s.set_p1_prefill(false, false)?;
                let r = s.prefill(&prompt[..*start]).map(|_| ());
                s.set_p1_prefill(pd, pm)?;
                r
            })?;
            let cmp = |x: &(Vec<f64>, Vec<u32>, Vec<Vec<f32>>)| {
                let n = x.0.len().min(b.0.len()) as f64;
                let d: Vec<f64> = x.0.iter().zip(&b.0).map(|(p, q)| p - q).collect();
                let mut kls: Vec<f64> = x.2.iter().zip(&b.2).map(|(p, q)| kl(q, p)).collect();
                kls.sort_by(f64::total_cmp);
                json!({"mean_nll": x.0.iter().sum::<f64>() / n, "mean_delta": d.iter().sum::<f64>() / n, "mean_abs_delta": d.iter().map(|v| v.abs()).sum::<f64>() / n,
                       "max_abs_delta": d.iter().fold(0f64, |m, v| m.max(v.abs())), "argmax_agree": x.1.iter().zip(&b.1).filter(|(p, q)| p == q).count() as f64 / n,
                       "kl_median": kls.get(kls.len() / 2).copied().unwrap_or(0.0), "kl_max": kls.last().copied().unwrap_or(0.0), "kl_rows": kls.len()})
            };
            let (ja, jc, jp) = (cmp(&a), cmp(&c), cmp(&p0));
            eprintln!("qwen4-turns: score {} new tokens: reuse {ja} | split {jc} | p0 prefix {jp}", tail.len() - 1);
            row["score"] = json!({"positions": tail.len() - 1, "split_off": SCORE_OFF, "cold_mean_nll": b.0.iter().sum::<f64>() / b.0.len() as f64, "reuse": ja, "split": jc, "p0_prefix": jp});
        }
        rows.push(row);
    }
    let report = json!({"dir": dir, "draft": draft_dir, "chain": chain, "n": n, "tmax": tmax, "capacity": cap, "turns": rows});
    std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
    Ok(true)
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4Spec {
    pub dir: String,
    pub draft_dir: String,
    pub out: String,
    pub capacity: u32,
    pub n: usize,
    pub sweep: Option<usize>,
    pub tmax: usize,
    pub depths: Vec<usize>,
    pub hnorms: Vec<astral_model::qwen4::mtp_ref::HNorm>,
    pub rotate: usize,
    pub checks: Vec<usize>,
    pub id_args: Vec<String>,
}

pub(super) fn parse_qwen4_spec_args(a: &[String]) -> std::result::Result<ParsedQwen4Spec, CliError> {
    use astral_model::qwen4::mtp_ref::HNorm;
    let bad = |m: String| usage_err("qwen4-spec", format!("qwen4-spec: {m}"));
    let mut pos = Vec::<String>::new();
    let (mut capacity, mut n, mut sweep, mut tmax) = (0u32, 192usize, None::<usize>, 128usize);
    let (mut depths, mut hnorms, mut rotate, mut checks, mut mtp_opts) = (vec![3usize], vec![HNorm::Global], 0usize, Vec::<usize>::new(), false);
    let list = |v: &str| v.split(',').map(|x| x.parse::<usize>().ok()).collect::<Option<Vec<_>>>().filter(|l| !l.is_empty());

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--capacity") => {
                let v = p.take_value("--capacity").map_err(bad)?;
                capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?;
            }
            args::Arg::Option("--n") => {
                let v = p.take_value("--n").map_err(bad)?;
                n = v.parse().ok().filter(|&x: &usize| x > 0).ok_or_else(|| bad(format!("n {v}")))?;
            }
            args::Arg::Option("--tmax") => {
                let v = p.take_value("--tmax").map_err(bad)?;
                tmax = v.parse().ok().filter(|t| (1..=8192).contains(t)).ok_or_else(|| bad(format!("tmax {v} (1..=8192)")))?;
            }
            args::Arg::Option("--sweep") => {
                let v = p.take_value("--sweep").map_err(bad)?;
                sweep = Some(v.parse().map_err(|_| bad(format!("sweep {v}")))?);
            }
            args::Arg::Option("--depth") => {
                let v = p.take_value("--depth").map_err(bad)?;
                depths = list(v).filter(|l| !l.contains(&0)).ok_or_else(|| bad(format!("depth {v}")))?;
                mtp_opts = true;
            }
            args::Arg::Option("--hnorm") => {
                let v = p.take_value("--hnorm").map_err(bad)?;
                hnorms = v.split(',').map(HNorm::parse).collect::<Option<Vec<_>>>().ok_or_else(|| bad(format!("hnorm {v} (global or stream)")))?;
                mtp_opts = true;
            }
            args::Arg::Option("--rotate") => {
                let v = p.take_value("--rotate").map_err(bad)?;
                rotate = v.parse().map_err(|_| bad(format!("rotate {v}")))?;
                mtp_opts = true;
            }
            args::Arg::Option("--fresh-check") => {
                let v = p.take_value("--fresh-check").map_err(bad)?;
                checks = list(v).ok_or_else(|| bad(format!("fresh-check {v}")))?;
                mtp_opts = true;
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-spec").expect("qwen4-spec registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_arity(&pos_refs, 4, None, spec.usage).map_err(bad)?;
    let mut it = pos.into_iter();
    let dir = it.next().expect("arity checked");
    let draft_dir = it.next().expect("arity checked");
    let out = it.next().expect("arity checked");
    let id_args: Vec<String> = it.collect();
    let mtp = draft_dir == "mtp";
    let none = draft_dir == "none";
    if (mtp || none) && sweep.is_some() {
        return Err(bad("--sweep takes a DFlash2 draft".into()));
    }
    if !mtp && mtp_opts {
        return Err(bad("--depth, --hnorm, --rotate and --fresh-check take the mtp draft".into()));
    }
    Ok(ParsedQwen4Spec { dir, draft_dir, out, capacity, n, sweep, tmax, depths, hnorms, rotate, checks, id_args })
}

pub(super) fn cmd_qwen4_spec(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_spec(parse_qwen4_spec_args(a)?)?)
}

fn run_qwen4_spec(parsed: ParsedQwen4Spec) -> Result<bool> {
    use astral_loader::safetensors_set::SafetensorsSet;
    use astral_model::qwen4::draft::ProposalDetail;
    use astral_model::qwen4::draft_ref::DraftSpec;
    use astral_model::qwen4::mtp_ref::HNorm;
    use astral_model::qwen4::session::{Session, Weights};
    use serde_json::json;
    use std::time::Instant;
    let (dir, draft_dir, out) = (parsed.dir.as_str(), parsed.draft_dir.as_str(), parsed.out.as_str());
    let ParsedQwen4Spec { capacity, n, sweep, tmax, depths, hnorms, rotate, checks, .. } = parsed;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-spec: {m}"));
    let ids = read_ids(&parsed.id_args)?;
    let mtp = draft_dir == "mtp";
    let none = draft_dir == "none";
    let ddir = std::path::Path::new(draft_dir);
    let block = if none {
        1
    } else if mtp {
        depths.iter().max().expect("depths is not empty") + 1
    } else {
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(ddir.join("config.json"))?).map_err(|e| bad(format!("draft config: {e}")))?;
        DraftSpec::from_value(&cfg)?.block
    };
    if let Some(f) = sweep
        && (f == 0 || f + block > ids.len())
    {
        return Err(bad(format!("sweep from {f}: needs 1 <= first and first + {block} <= {} ids", ids.len())));
    }
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let mut marks = vec![("context", ctx.mem_info()?)];
    let t0 = Instant::now();
    let w = Weights::load(&ctx, std::path::Path::new(dir), |l| eprintln!("qwen4-spec: layer {l} loaded ({:.0} s)", t0.elapsed().as_secs_f64()))?;
    let weight_bytes = w.bytes as u64;
    marks.push(("weights", ctx.mem_info()?));
    let c = w.spec.qsa.compress;
    let need = (ids.len() + if sweep.is_some() { 0 } else { n } + block + 1) as u32;
    let cap = capacity.max(need).next_multiple_of(c);
    let mut sess = Session::new(&ctx, w, cap, tmax, block)?;
    marks.push(("session", ctx.mem_info()?));
    let load_s = t0.elapsed().as_secs_f64();
    let fp_plain = format!("{:016x}", sess.plan().fingerprint());
    // Plain greedy decoding first, without the draft.
    let plain = if sweep.is_none() {
        let tp = Instant::now();
        // Q4-21 (ASTRAL_SPEC_HASH=1): the prompt's last logits row read back, its bits hashed (FNV-1a), to compare launch sizes.
        let (mut t, hash) = if astral_core::settings::var_os("ASTRAL_SPEC_HASH").is_some_and(|v| v == "1") {
            let l = sess.prefill(&ids)?;
            let h = l.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| x.to_bits().to_le_bytes().iter().fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)));
            (argmax(&l), Some(format!("{h:016x}")))
        } else {
            (sess.prefill_greedy(&ids)?, None)
        };
        let prefill_ms = ms(tp);
        // Q4-20: graph shapes captured outside the timed decode, as a server does at start.
        let tw = Instant::now();
        let graphs = sess.warm_graphs()?;
        let warm_ms = ms(tw);
        let mut toks = Vec::with_capacity(n);
        let td = Instant::now();
        loop {
            toks.push(t);
            if toks.len() == n {
                break;
            }
            t = sess.step_greedy(t)?;
        }
        let r = json!({"tokens": toks, "prefill_ms": prefill_ms, "decode_ms": ms(td), "steps": n - 1, "graph_replays": sess.graph_replays(), "graphs": graphs, "graph_warm_ms": warm_ms, "prefill_hash": hash});
        sess.reset()?;
        Some(r)
    } else {
        None
    };
    if none {
        marks.push(("end", ctx.mem_info()?));
        let (mem, ledger_ok) = qwen4_memory(&marks, &sess, weight_bytes, tmax)?;
        let plain = plain.unwrap_or_default();
        let (pre, dec) = (plain["prefill_ms"].as_f64().unwrap_or(0.0), plain["decode_ms"].as_f64().unwrap_or(0.0));
        let report = json!({"dir": dir, "draft": "none", "ids": ids.len(), "capacity": cap, "tmax": tmax, "lmax": block, "plan_fingerprint": fp_plain,
                            "load_seconds": load_s, "gemv_shared": sess.gemv_shared(), "greedy": if sess.gpu_greedy() { "gpu" } else { "host" },
                            "moe_group": sess.moe_group(), "moe_sort": sess.moe_sort(), "p1_prefill": sess.p1_prefill(), "hc_tile": sess.hc_tile(),
                            "dense": sess.w.dense, "experts": sess.w.experts, "kv": sess.kv_mode(), "weight_arena": sess.w.arena, "plain": plain, "memory": mem});
        std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
        if !ledger_ok {
            return Err(bad("the state ledger differs from the session's buffers (see the json)".into()));
        }
        eprintln!("qwen4-spec: plain only: {} ids, capacity {cap}, prefill {pre:.0} ms, {} steps in {dec:.0} ms", ids.len(), n - 1);
        return Ok(true);
    }
    let tl = Instant::now();
    let draft_bytes = if mtp { sess.attach_mtp(hnorms[0], block - 1)? } else { sess.attach_draft(ddir)? };
    let draft_load_s = tl.elapsed().as_secs_f64();
    // Q4-20: the attach dropped the graphs; every shape captured again outside the timed rounds.
    let tw = Instant::now();
    let graphs = sess.warm_graphs()?;
    let graph_warm = json!({"graphs": graphs, "ms": ms(tw)});
    marks.push(("draft", ctx.mem_info()?));
    let fp_draft = format!("{:016x}", sess.plan().fingerprint());
    let (ring, dw, ds, ddense, darena) = if mtp {
        let (_, _, w, s) = sess.mtp_info().ok_or_else(|| bad("MTP draft not attached".into()))?;
        (0, w, s, "bf16", None)
    } else {
        let d = sess.draft().ok_or_else(|| bad("draft not attached".into()))?;
        (d.ring, d.weight_bytes, d.state_bytes, d.dense, d.arena)
    };
    let mut report = json!({"dir": dir, "draft": draft_dir, "ids": ids, "capacity": cap, "tmax": tmax, "lmax": block, "block": block,
                            "plan_fingerprint": fp_plain, "plan_fingerprint_draft": fp_draft, "load_seconds": load_s, "draft_load_seconds": draft_load_s,
                            "draft_bytes": draft_bytes, "graph_warm": graph_warm, "draft_weight_bytes": dw, "draft_state_bytes": ds, "draft_ring": ring, "draft_dense": ddense, "draft_arena": darena, "gemv_shared": sess.gemv_shared(), "commit_mode": format!("{:?}", sess.commit_mode()),
                            "greedy": if sess.gpu_greedy() { "gpu" } else { "host" }, "moe_group": sess.moe_group(), "moe_sort": sess.moe_sort(), "p1_prefill": sess.p1_prefill(), "hc_tile": sess.hc_tile(),
                            "dense": sess.w.dense, "experts": sess.w.experts, "kv": sess.kv_mode(), "weight_arena": sess.w.arena});
    if mtp {
        report["mtp"] = json!({"depths": depths, "hnorms": hnorms.iter().map(|h| h.name()).collect::<Vec<_>>(), "experts": "nvfp4", "rotate": rotate, "fresh_check": checks});
    }
    if let Some(first) = sweep {
        // The draft's proposal at every anchor of a fixed stream (CPU comparison, round consistency).
        let set = SafetensorsSet::open(ddir)?;
        let rank = sess.draft().map_or(0, |d| d.spec.selector_rank);
        let book = |name: &str, tok: u32| -> Result<Vec<f64>> {
            let mut b = vec![0u8; 2 * rank];
            set.read_range(name, u64::from(tok) * 2 * rank as u64, &mut b)?;
            Ok(b.as_chunks::<2>().0.iter().map(|c| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))).collect())
        };
        let ts = Instant::now();
        sess.prefill(&ids[..first])?;
        let last = ids.len() - block;
        let mut sw = Vec::with_capacity(last + 1 - first);
        for (a, &tok) in ids.iter().enumerate().take(last + 1).skip(first) {
            let mut det = ProposalDetail::default();
            let tp = Instant::now();
            let path = sess.propose(tok, Some(&mut det))?;
            let draft_ms = ms(tp);
            // Candidates come for all block - 1 rows; the path may be shorter (the draft floor), or empty.
            let k = det.cand_ids.len() / (block - 1).max(1);
            let mut scores = Vec::with_capacity(path.len());
            let mut prev = tok;
            for e in 0..path.len() {
                let p = book("candidate_selector.predecessor_codebook", prev)?;
                let g = &det.gate[e * rank..(e + 1) * rank];
                let row: Vec<f64> = (0..k)
                    .map(|j| {
                        let cnd = det.cand_ids[e * k + j];
                        let s = book("candidate_selector.successor_codebook", cnd.max(0) as u32)?;
                        Ok(f64::from(det.cand_logits[e * k + j]) + (0..rank).map(|r| s[r] * p[r] * f64::from(g[r])).sum::<f64>())
                    })
                    .collect::<Result<_>>()?;
                scores.push(row);
                prev = path[e];
            }
            sw.push(json!({"anchor_pos": a, "anchor": tok, "path": path, "draft_ms": draft_ms,
                           "cands": det.cand_ids.chunks(k).collect::<Vec<_>>(), "logits": det.cand_logits.chunks(k).collect::<Vec<_>>(), "scores": scores}));
            if a < last {
                sess.step(tok)?;
            }
        }
        report["sweep"] = json!({"first": first, "anchors": sw, "seconds": ts.elapsed().as_secs_f64()});
    } else {
        // Speculative decoding of the same prompt, once per configuration (DFlash2: one).
        let mut configs: Vec<(HNorm, usize)> = if mtp { hnorms.iter().flat_map(|&h| depths.iter().map(move |&d| (h, d))).collect() } else { vec![(HNorm::Global, block - 1)] };
        let nc = configs.len();
        configs.rotate_left(rotate % nc);
        let plain_toks = plain.as_ref().map(|p| p["tokens"].clone()).unwrap_or_default();
        let mut runs = Vec::with_capacity(nc);
        let want_chance = astral_core::settings::var_os("ASTRAL_SPEC_CHANCE").is_some_and(|v| v == "1");
        // L1 (v3.0.428, experimental): ASTRAL_Q4_DRAFT_TAIL=one reselects the last fresh proposal's later rows once after its
        // commit (Session::propose_tail; an empty reselection verifies the anchor alone), =fb proposes afresh instead of an
        // empty reselection.
        let tail_mode = match astral_core::settings::var("ASTRAL_Q4_DRAFT_TAIL").as_deref() {
            Err(_) | Ok("off") => 0u8,
            Ok("one") if !mtp => 1,
            Ok("fb") if !mtp => 2,
            Ok(v) => return Err(bad(format!("ASTRAL_Q4_DRAFT_TAIL={v}: off, one or fb (DFlash2 only)"))),
        };
        for (ci, &(hn, d)) in configs.iter().enumerate() {
            // The plain run left the session reset.
            if ci > 0 {
                sess.reset()?;
            }
            if mtp {
                sess.set_mtp_norm(hn)?;
            }
            let tp = Instant::now();
            let mut anchor = sess.prefill_greedy(&ids)?;
            let prefill_ms = ms(tp);
            let mut toks = vec![anchor];
            let mut rounds = Vec::new();
            let mut kept = Vec::new();
            let td = Instant::now();
            while toks.len() < n {
                let pos = sess.committed();
                let keep = mtp && checks.contains(&rounds.len());
                let mut lg = Vec::new();
                let ta = Instant::now();
                // Q4-17T: ASTRAL_SPEC_CHANCE=1 keeps the DFlash2 selector's chance of each draft in the round.
                let mut det = astral_model::qwen4::draft::ProposalDetail::default();
                let tail = if tail_mode > 0 { sess.propose_tail(anchor)? } else { None };
                let (drafts, source) = match tail {
                    Some(t) if !t.is_empty() || tail_mode == 1 => (t, "tail"),
                    Some(_) => (sess.propose(anchor, want_chance.then_some(&mut det))?, "fallback"),
                    None if mtp => (sess.propose_mtp(anchor, d, keep.then_some(&mut lg))?, "mtp"),
                    None => (sess.propose(anchor, want_chance.then_some(&mut det))?, "fresh"),
                };
                let draft_ms = ms(ta);
                let mut step = vec![anchor];
                step.extend_from_slice(&drafts);
                let tv = Instant::now();
                let choice = sess.verify_greedy(&step)?;
                let verify_ms = ms(tv);
                // L0 (ASTRAL_Q4_ROUTE_LOG=1): the verify's distinct routed experts, summed over the visits.
                let experts = sess.route_distinct(step.len())?.map(|d| d.iter().sum::<usize>());
                let mut acc = 0;
                while acc < drafts.len() && choice[acc] == drafts[acc] {
                    acc += 1;
                }
                let bonus = choice[acc];
                let tc = Instant::now();
                sess.commit(acc)?;
                let commit_ms = ms(tc);
                if keep {
                    kept.push((rounds.len(), pos as usize, anchor, drafts.clone(), lg));
                }
                toks.extend_from_slice(&drafts[..acc]);
                toks.push(bonus);
                rounds.push(json!({"pos": pos, "anchor": anchor, "drafts": drafts, "accepted": acc, "bonus": bonus,
                                   "draft_ms": draft_ms, "verify_ms": verify_ms, "commit_ms": commit_ms}));
                if want_chance {
                    rounds.last_mut().expect("just pushed")["chance"] = json!(det.chance);
                }
                if tail_mode > 0 {
                    rounds.last_mut().expect("just pushed")["source"] = json!(source);
                }
                if let Some(e) = experts {
                    rounds.last_mut().expect("just pushed")["experts"] = json!(e);
                }
                anchor = bonus;
            }
            let decode_ms = ms(td);
            let produced = toks.len();
            // Incremental against fresh MTP state at the kept rounds.
            let mut fresh = Vec::with_capacity(kept.len());
            for (ri, pos, a, dr, lg) in kept {
                sess.reset()?;
                sess.set_mtp_norm(hn)?;
                let mut context = ids.clone();
                context.extend_from_slice(&toks[..pos - ids.len()]);
                let fa = argmax(&sess.prefill(&context)?);
                let mut fl = Vec::new();
                let fd = sess.propose_mtp(fa, d, Some(&mut fl))?;
                let bitwise = lg.len() == fl.len() && lg.iter().zip(&fl).all(|(x, y)| x.to_bits() == y.to_bits());
                let diff = lg.iter().zip(&fl).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                fresh.push(json!({"round": ri, "pos": pos, "anchor": a, "fresh_anchor": fa, "drafts": dr, "fresh_drafts": fd,
                                  "equal": a == fa && dr == fd, "logits_bitwise": bitwise, "max_abs_diff": diff}));
            }
            toks.truncate(n);
            let equal = plain_toks == json!(toks);
            eprintln!("qwen4-spec: {hn:?} depth {d}: {} rounds, {produced} tokens, equal to plain greedy: {equal}", rounds.len());
            let mut run = json!({"tokens": toks, "produced": produced, "prefill_ms": prefill_ms, "decode_ms": decode_ms, "rounds": rounds, "equal_to_plain": equal});
            if tail_mode > 0 {
                run["tail_mode"] = json!(["off", "one", "fb"][tail_mode as usize]);
            }
            if mtp {
                run["hnorm"] = json!(hn.name());
                run["depth"] = json!(d);
                run["fresh_check"] = json!(fresh);
            }
            runs.push(run);
        }
        report["plain"] = plain.unwrap_or_default();
        if mtp {
            report["spec_runs"] = json!(runs);
        } else {
            report["spec"] = runs.swap_remove(0);
        }
    }
    marks.push(("end", ctx.mem_info()?));
    let (mem, ledger_ok) = qwen4_memory(&marks, &sess, weight_bytes, tmax)?;
    report["memory"] = mem;
    std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
    if !ledger_ok {
        return Err(bad("the state ledger differs from the session's buffers (see the json)".into()));
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use astral_model::qwen4::mtp_ref::HNorm;

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn usage_msg<T>(res: std::result::Result<T, CliError>) -> (&'static str, String) {
        match res {
            Ok(_) => panic!("expected usage error, got Ok"),
            Err(CliError::Usage { cmd: Some(cmd), msg }) => (cmd, msg),
            Err(CliError::Usage { cmd: None, msg }) => panic!("expected command-scoped usage error, got {msg}"),
            Err(CliError::Runtime(e)) => panic!("expected usage error, got runtime error: {e}"),
        }
    }

    #[test]
    fn qwen4_prof_parses_equals_space_double_dash_and_rejects_invalid() {
        let a = parse_qwen4_prof_args(&strs(&[
            "dir",
            "out",
            "--capacity=8192",
            "--tmax=256",
            "--append=4",
            "--decode=16",
            "--verify=1,4,8",
            "--steps=@steps.txt",
            "--force=routes.json",
            "--reps=3",
            "--gap-ms=100",
            "--loop=ldir",
            "--passes=2",
            "1",
            "2",
        ]))
        .unwrap();
        let b = parse_qwen4_prof_args(&strs(&[
            "--capacity",
            "8192",
            "--tmax",
            "256",
            "--append",
            "4",
            "--decode",
            "16",
            "--verify",
            "1,4,8",
            "--steps",
            "@steps.txt",
            "--force",
            "routes.json",
            "--reps",
            "3",
            "--gap-ms",
            "100",
            "--loop",
            "ldir",
            "--passes",
            "2",
            "dir",
            "out",
            "1",
            "2",
        ]))
        .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.widths, vec![1, 4, 8]);
        assert_eq!(a.steps_arg.as_deref(), Some("@steps.txt"));

        let dashed = parse_qwen4_prof_args(&strs(&["--draft=ddir", "--", "-dir", "-out", "1"])).unwrap();
        assert_eq!(dashed.dir, "-dir");
        assert_eq!(dashed.draft_dir.as_deref(), Some("ddir"));

        for (argv, needle) in [
            (vec!["dir", "out"], "requires at least 3 arguments"),
            (vec!["dir", "out", "--decode=0", "1"], "decode"),
            (vec!["dir", "out", "--tmax=0", "1"], "tmax"),
            (vec!["dir", "out", "--reps=0", "1"], "reps"),
            (vec!["dir", "out", "--verify=0", "1"], "verify width"),
            (vec!["dir", "out", "--verify=17", "1"], "verify width"),
            (vec!["dir", "out", "--passes=2", "1"], "--passes needs --loop"),
            (vec!["dir", "out", "--loop=l", "--draft=d", "1"], "--draft needs the trunk plan"),
            (vec!["dir", "out", "--bogus", "1"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_prof_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-prof", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }

    #[test]
    fn qwen4_turns_parses_equals_space_double_dash_and_rejects_invalid() {
        let a = parse_qwen4_turns_args(&strs(&["dir", "none", "out", "--turns=2,4", "--chain", "--score", "--capacity=4096", "--tmax=256", "--n=32", "1", "2", "3", "4"])).unwrap();
        let b = parse_qwen4_turns_args(&strs(&["--turns", "2,4", "--chain", "--score", "--capacity", "4096", "--tmax", "256", "--n", "32", "dir", "none", "out", "1", "2", "3", "4"])).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.turns, vec![2, 4]);
        assert!(a.chain && a.score);

        let dashed = parse_qwen4_turns_args(&strs(&["--turns=1,2", "--", "-dir", "none", "-out", "1", "2"])).unwrap();
        assert_eq!(dashed.dir, "-dir");
        assert_eq!(dashed.out, "-out");

        for (argv, needle) in [
            (vec!["dir", "none", "out", "--turns=1,2"], "requires at least 4 arguments"),
            (vec!["dir", "none", "out", "1", "2"], "--turns"),
            (vec!["dir", "none", "out", "--turns=4,2", "1", "2", "3", "4"], "--turns"),
            (vec!["dir", "none", "out", "--turns=2,2", "1", "2"], "--turns"),
            (vec!["dir", "none", "out", "--turns=0,2", "1", "2"], "turns"),
            (vec!["dir", "none", "out", "--turns=1", "--n=0", "1"], "n 0"),
            (vec!["dir", "none", "out", "--turns=1", "--tmax=0", "1"], "tmax"),
            (vec!["dir", "none", "out", "--turns=1", "--chain=1", "1"], "does not take a value"),
            (vec!["dir", "none", "out", "--turns=1", "--score=1", "1"], "does not take a value"),
            (vec!["dir", "none", "out", "--turns=1", "--bogus", "1"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_turns_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-turns", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }

    #[test]
    fn qwen4_spec_parses_equals_space_double_dash_and_rejects_invalid() {
        let a = parse_qwen4_spec_args(&strs(&["dir", "none", "out", "--capacity=4096", "--tmax=256", "--n=64", "1", "2"])).unwrap();
        let b = parse_qwen4_spec_args(&strs(&["--capacity", "4096", "--tmax", "256", "--n", "64", "dir", "none", "out", "1", "2"])).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.tmax, 256);
        assert_eq!(a.n, 64);

        let mtp_a = parse_qwen4_spec_args(&strs(&["dir", "mtp", "out", "--depth=2,4", "--hnorm=global,stream", "--rotate=1", "--fresh-check=0,2", "1", "2"])).unwrap();
        let mtp_b = parse_qwen4_spec_args(&strs(&["--depth", "2,4", "--hnorm", "global,stream", "--rotate", "1", "--fresh-check", "0,2", "dir", "mtp", "out", "1", "2"])).unwrap();
        assert_eq!(mtp_a, mtp_b);
        assert_eq!(mtp_a.depths, vec![2, 4]);
        assert_eq!(mtp_a.hnorms, vec![HNorm::Global, HNorm::PerStream]);
        assert_eq!(mtp_a.rotate, 1);
        assert_eq!(mtp_a.checks, vec![0, 2]);

        let dashed = parse_qwen4_spec_args(&strs(&["--sweep=2", "--", "-dir", "-draft", "-out", "1", "2"])).unwrap();
        assert_eq!(dashed.dir, "-dir");
        assert_eq!(dashed.sweep, Some(2));

        for (argv, needle) in [
            (vec!["dir", "none", "out"], "requires at least 4 arguments"),
            (vec!["dir", "none", "out", "--n=0", "1"], "n 0"),
            (vec!["dir", "none", "out", "--tmax=0", "1"], "tmax"),
            (vec!["dir", "none", "out", "--tmax=8193", "1"], "tmax"),
            (vec!["dir", "none", "out", "--sweep=2", "1"], "--sweep takes a DFlash2 draft"),
            (vec!["dir", "mtp", "out", "--sweep=2", "1"], "--sweep takes a DFlash2 draft"),
            (vec!["dir", "none", "out", "--depth=2", "1"], "take the mtp draft"),
            (vec!["dir", "draft_dir", "out", "--hnorm=stream", "1"], "take the mtp draft"),
            (vec!["dir", "mtp", "out", "--depth=0", "1"], "depth"),
            (vec!["dir", "mtp", "out", "--hnorm=bad", "1"], "hnorm"),
            (vec!["dir", "none", "out", "--bogus", "1"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_spec_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-spec", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }
}
