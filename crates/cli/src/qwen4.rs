// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Qwen4: the GPU against its references, transactions, the native MTP draft.

use super::*;

/// LQ-F03: device memory used at each mark (`cuMemGetInfo`, device-wide; the queues check the GPU
/// is idle first) and the session's state ledger; false when a ledger item differs from the bytes
/// the session allocated.
pub(super) fn qwen4_memory(marks: &[(&str, (usize, usize))], sess: &astral_model::qwen4::session::Session, weight_bytes: u64, tmax: usize) -> Result<(serde_json::Value, bool)> {
    use serde_json::json;
    let ledger = sess.state_ledger()?;
    let ok = ledger.iter().all(|r| r.1 == r.2);
    let total = marks.first().map_or(0, |m| m.1 .1) as u64;
    Ok((
        json!({
            "total": total, "used": marks.iter().map(|(n, (f, t))| json!({"mark": n, "used": (t - f) as u64})).collect::<Vec<_>>(),
            "weight_bytes": weight_bytes, "dense": sess.w.dense, "experts": sess.w.experts, "kv": sess.kv_mode(), "weight_arena": sess.w.arena, "workspace_estimate": astral_model::qwen4::memory::workspace_estimate(&sess.w.spec, tmax as u64),
            "ledger": ledger.iter().map(|r| json!({"name": r.0, "planned": r.1, "allocated": r.2})).collect::<Vec<_>>(),
            "ledger_match": ok, "state_allocated": ledger.iter().map(|r| r.2).sum::<u64>(),
        }),
        ok,
    ))
}

/// `qwen4-gpu <dir> <out> [--capacity n] [--teacher <ref out>] [--generate n] [--dump-layers a,b [--kept-only]] [--tmax n] [--score-bytes n] [--loop <dir> [--passes T] [--loop-fault f]] [--router] <ids...|@file>`: the Q4-08 GPU
/// session (profile P0) on a Qwen4 release checkpoint. Runs the prompt in one launch with every
/// layer's output copied out and writes `<out>.json` (as `qwen4-ref`: per position the top 10, the
/// log-sum-exp and the next token's NLL; per layer the stream RMS; QSA kept counts; plus load and
/// run times and device bytes), `<out>.logits.f32` and `<out>.layers.f32`. With `--teacher`, the
/// prompt runs a second time with each layer's input replaced by the reference's
/// (`<ref out>.layers.f32` of `qwen4-ref` on the same ids): `<out>.teacher.layers.f32` is every
/// layer's output from the reference's input. Then the prompt runs one token per launch and
/// `stepwise` reports each position's largest logit difference from the trace (chunk invariance).
/// `--generate n`: then n greedy steps from the prompt. `--dump-layers a,b` (Q4-09b) replaces all of
/// that: the prompt (any length up to the capacity) runs in launches of `--tmax` (default 128;
/// Q4-10a compares launch sizes) and each listed layer's
/// input and output streams go to `<out>.L<l>.in.f32` / `.out.f32`, its attention input (`[tokens][hidden]`,
/// the Q4-11 `NextAttnInput` tensor) to `.attn_in.f32`, a QSA layer's kept blocks per
/// token to `<out>.L<l>.kept.u32` (count, then blocks, little-endian u32). `--score-bytes n` caps the
/// indexer score buffer (default `INDEXER_SCORE_BYTES`; a small cap checks that grouped scoring
/// keeps the same blocks). Any NaN or infinity in what is written fails the run after writing.
/// `--kept-only` (Q4-17, QSA block recall at long contexts): only the kept blocks are collected and written.
/// `--loop <dir> [--passes T]` (LQ-R01): the looped trunk of the Looped-Qwen4 checkpoint in `<dir>`
/// (`ckpt_best.json`, `ckpt_best.safetensors`) at T passes (default its `num_passes`); layers, teacher
/// inputs and dumps then index the plan's visits. `--loop-fault f` (LQ-R02 negative controls: rem,
/// unfolded, norm, nomix, shared) builds that defect into the loop; the receipt's `loop` names it.
///
/// `--router` (LQ-R02b): also `<out>.router.f32` and, with `--teacher`, `<out>.teacher.router.f32`: every visit's
/// router logits, `[visits][tokens][experts]`.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4Gpu {
    pub dir: String,
    pub out: String,
    pub id_args: Vec<String>,
    pub capacity: u32,
    pub teacher: Option<String>,
    pub generate: usize,
    pub dump: Option<Vec<usize>>,
    pub score_bytes: u64,
    pub dump_tmax: usize,
    pub loop_dir: Option<String>,
    pub passes: Option<u32>,
    pub loop_fault: Option<(String, astral_model::qwen4::session::LoopFault)>,
    pub router: bool,
    pub kept_only: bool,
}

pub(super) fn parse_qwen4_gpu_args(a: &[String]) -> std::result::Result<ParsedQwen4Gpu, CliError> {
    let bad = |m: String| usage_err("qwen4-gpu", format!("qwen4-gpu: {m}"));
    let mut pos = Vec::<String>::new();
    let (mut capacity, mut teacher, mut generate, mut dump) = (8192u32, None::<String>, 0usize, None::<Vec<usize>>);
    let mut score_bytes = astral_model::qwen4::memory::INDEXER_SCORE_BYTES;
    let mut dump_tmax = 128usize;
    let (mut loop_dir, mut passes) = (None::<String>, None::<u32>);
    let mut loop_fault = None::<(String, astral_model::qwen4::session::LoopFault)>;
    let (mut router, mut kept_only) = (false, false);

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--router") => {
                p.expect_no_value("--router").map_err(bad)?;
                router = true;
            }
            args::Arg::Option("--kept-only") => {
                p.expect_no_value("--kept-only").map_err(bad)?;
                kept_only = true;
            }
            args::Arg::Option("--capacity") => {
                let v = p.take_value("--capacity").map_err(bad)?;
                capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?;
            }
            args::Arg::Option("--loop-fault") => {
                let v = p.take_value("--loop-fault").map_err(bad)?;
                let fault = astral_model::qwen4::session::LoopFault::parse(v).ok_or_else(|| bad(format!("loop fault {v}")))?;
                loop_fault = Some((v.to_string(), fault));
            }
            args::Arg::Option("--teacher") => teacher = Some(p.take_value("--teacher").map_err(bad)?.to_string()),
            args::Arg::Option("--generate") => {
                let v = p.take_value("--generate").map_err(bad)?;
                generate = v.parse().map_err(|_| bad(format!("generate {v}")))?;
            }
            args::Arg::Option("--score-bytes") => {
                let v = p.take_value("--score-bytes").map_err(bad)?;
                score_bytes = v.parse().map_err(|_| bad(format!("score bytes {v}")))?;
            }
            args::Arg::Option("--tmax") => {
                let v = p.take_value("--tmax").map_err(bad)?;
                dump_tmax = v.parse().ok().filter(|t| (1..=8192).contains(t)).ok_or_else(|| bad(format!("tmax {v} (1..=8192)")))?;
            }
            args::Arg::Option("--dump-layers") => {
                let v = p.take_value("--dump-layers").map_err(bad)?;
                let layers = v.split(',').map(|x| x.parse::<usize>().map_err(|_| bad(format!("layer {x}")))).collect::<std::result::Result<Vec<_>, _>>()?;
                dump = Some(layers);
            }
            args::Arg::Option("--loop") => loop_dir = Some(p.take_value("--loop").map_err(bad)?.to_string()),
            args::Arg::Option("--passes") => {
                let v = p.take_value("--passes").map_err(bad)?;
                passes = Some(v.parse().ok().filter(|&n: &u32| n > 0).ok_or_else(|| bad(format!("passes {v} (must be >= 1)")))?);
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-gpu").expect("qwen4-gpu registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_arity(&pos_refs, 3, None, spec.usage).map_err(bad)?;
    if kept_only && dump.is_none() {
        return Err(bad("--kept-only needs --dump-layers".into()));
    }
    if loop_dir.is_none() && (passes.is_some() || loop_fault.is_some()) {
        return Err(bad("--passes and --loop-fault need --loop".into()));
    }
    let mut it = pos.into_iter();
    let dir = it.next().expect("arity checked");
    let out = it.next().expect("arity checked");
    let id_args: Vec<String> = it.collect();
    Ok(ParsedQwen4Gpu { dir, out, id_args, capacity, teacher, generate, dump, score_bytes, dump_tmax, loop_dir, passes, loop_fault, router, kept_only })
}

pub(super) fn cmd_qwen4_gpu(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_gpu(parse_qwen4_gpu_args(a)?)?)
}

fn run_qwen4_gpu(parsed: ParsedQwen4Gpu) -> Result<bool> {
    use astral_model::qwen4::session::{Session, Weights};
    use serde_json::json;
    let (dir, out) = (parsed.dir.as_str(), parsed.out.as_str());
    let ParsedQwen4Gpu { capacity, teacher, generate, dump, score_bytes, dump_tmax, loop_dir, passes, loop_fault, router, kept_only, .. } = parsed;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-gpu: {m}"));
    let toks = read_ids(&parsed.id_args)?;
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let mut marks = vec![("context", ctx.mem_info()?)];
    let t0 = std::time::Instant::now();
    let w = Weights::load(&ctx, std::path::Path::new(dir), |l| eprintln!("qwen4-gpu: layer {l} loaded ({:.0} s)", t0.elapsed().as_secs_f64()))?;
    let (load_s, weight_bytes) = (t0.elapsed().as_secs_f64(), w.bytes);
    marks.push(("weights", ctx.mem_info()?));
    // LQ-R01: the looped trunk of the checkpoint in --loop at --passes (default: its num_passes).
    let looped = match &loop_dir {
        None => None,
        Some(d) => {
            let lr = astral_model::qwen4::loop_ref::LoopRef::open(d)?;
            let t = passes.unwrap_or(lr.cfg.num_passes);
            let mut info = json!({"dir": d, "passes": t, "core": [lr.cfg.core.start, lr.cfg.core.end], "mixer_layers": lr.cfg.mixer_layers,
                                  "s_hat_mode": lr.cfg.s_hat.name(), "zero_lora_b": lr.zero_lora_b});
            let fault = loop_fault.as_ref().map_or(Default::default(), |f| f.1);
            if let Some((name, _)) = &loop_fault {
                info["fault"] = json!(name);
            }
            Some((astral_model::qwen4::session::LoopWeights::upload_with(&ctx, &lr, t, fault)?, info))
        }
    };
    let loop_info = looped.as_ref().map(|l| l.1.clone());
    let mut looped = looped.map(|l| l.0);
    let open = |w: Weights, cap: u32, tmax: usize, lmax: usize, lw: Option<astral_model::qwen4::session::LoopWeights>| match lw {
        None => Session::new_with_score_cap(&ctx, w, cap, tmax, lmax, score_bytes),
        Some(lw) => Session::new_looped(&ctx, w, lw, cap, tmax, lmax, score_bytes),
    };
    if let Some(layers) = dump {
        // Q4-09b / Q4-10a: the prompt in launches of --tmax (default 128) from position 0, the listed
        // layers captured.
        let cap = capacity.max(toks.len() as u32).next_multiple_of(w.spec.qsa.compress);
        let mut sess = open(w, cap, dump_tmax, 1, looped.take())?;
        marks.push(("session", ctx.mem_info()?));
        let t1 = std::time::Instant::now();
        let d = if kept_only { sess.dump_kept(&toks, &layers)? } else { sess.dump(&toks, &layers)? };
        marks.push(("end", ctx.mem_info()?));
        let (mem, ledger_ok) = qwen4_memory(&marks, &sess, weight_bytes as u64, dump_tmax)?;
        let run_s = t1.elapsed().as_secs_f64();
        let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let nonfinite: usize = d.iter().map(|e| e.input.iter().chain(&e.output).chain(&e.attn_in).filter(|x| !x.is_finite()).count()).sum();
        for e in &d {
            if !kept_only {
                std::fs::write(format!("{out}.L{}.in.f32", e.layer), f32s(&e.input))?;
                std::fs::write(format!("{out}.L{}.out.f32", e.layer), f32s(&e.output))?;
                std::fs::write(format!("{out}.L{}.attn_in.f32", e.layer), f32s(&e.attn_in))?;
            }
            if !e.kept.is_empty() {
                std::fs::write(format!("{out}.L{}.kept.u32", e.layer), kept_u32(&e.kept))?;
            }
        }
        let report = json!({"dir": dir, "tokens": toks.len(), "capacity": cap, "layers": layers, "load_seconds": load_s, "weight_bytes": weight_bytes, "dump_seconds": run_s, "score_bytes": score_bytes, "tmax": dump_tmax, "kept_only": kept_only, "kv": sess.kv_mode(), "nonfinite": nonfinite, "memory": mem,
                            "loop": loop_info, "plan_fingerprint": format!("{:016x}", sess.plan().fingerprint()), "visits": sess.plan().visits.len()});
        std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
        if nonfinite > 0 {
            return Err(bad(format!("{nonfinite} non-finite values in the dumped layers")));
        }
        if !ledger_ok {
            return Err(bad("the state ledger differs from the session's buffers (see the json)".into()));
        }
        eprintln!("qwen4-gpu: dumped layers {layers:?} over {} tokens in {run_s:.1} s", toks.len());
        return Ok(true);
    }
    let tmax = toks.len().clamp(1, 128);
    if toks.len() > tmax {
        return Err(bad(format!("{} tokens; a trace runs at most {tmax} in one launch", toks.len())));
    }
    let mut sess = open(w, capacity, tmax, tmax, looped.take())?;
    marks.push(("session", ctx.mem_info()?));
    let spec = sess.w.spec.clone();
    let (v, shw) = (spec.vocab as usize, (spec.hidden * spec.hc.streams) as usize);
    let t1 = std::time::Instant::now();
    let tr = sess.trace(&toks, None)?;
    let run_s = t1.elapsed().as_secs_f64();
    let report_of = |logits: &[f32]| -> Vec<serde_json::Value> {
        logits
            .chunks(v)
            .enumerate()
            .map(|(p, l)| {
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = mx + l.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
                let mut idx: Vec<usize> = (0..v).collect();
                idx.select_nth_unstable_by(10, |&a, &b| l[b].total_cmp(&l[a]));
                let mut top = idx[..10].to_vec();
                top.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                let next = toks.get(p + 1).map(|&n| lse - l[n as usize] as f64);
                let nonfinite = l.iter().filter(|x| !x.is_finite()).count();
                json!({"token": toks[p], "top": top.iter().map(|&i| json!([i, l[i]])).collect::<Vec<_>>(), "logsumexp": lse, "next_nll": next, "nonfinite": nonfinite})
            })
            .collect()
    };
    let rms = |o: &[f32]| -> Vec<f64> { o.chunks(shw).map(|x| (x.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>() / shw as f64).sqrt()).collect() };
    let mut report = json!({
        "dir": dir, "tokens": toks, "capacity": capacity, "profile": "P0 Q4-W4A16-REF (f32 activations, eager)",
        "plan_fingerprint": format!("{:016x}", sess.plan().fingerprint()), "loop": loop_info, "visits": sess.plan().visits.len(),
        "gemv_shared": sess.gemv_shared(), "load_seconds": load_s, "weight_bytes": weight_bytes, "trace_seconds": run_s,
        "positions": report_of(&tr.logits), "layer_rms": tr.layer_out.iter().map(|o| rms(o)).collect::<Vec<_>>(),
        "qsa_kept": tr.kept.iter().map(|(li, k)| json!({"layer": li, "kept": k.iter().map(Vec::len).collect::<Vec<_>>()})).collect::<Vec<_>>(),
    });
    let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let nf = |v: &[f32]| v.iter().filter(|x| !x.is_finite()).count();
    // NaN / Inf gate: every array written is counted; the run fails at the end if any count is non-zero.
    let mut nonfinite = json!({"logits": nf(&tr.logits), "layers": tr.layer_out.iter().map(|o| nf(o)).sum::<usize>()});
    std::fs::write(format!("{out}.logits.f32"), f32s(&tr.logits))?;
    std::fs::write(format!("{out}.layers.f32"), tr.layer_out.iter().flat_map(|o| f32s(o)).collect::<Vec<u8>>())?;
    if router {
        std::fs::write(format!("{out}.router.f32"), tr.router.iter().flat_map(|o| f32s(o)).collect::<Vec<u8>>())?;
        report["router"] = json!({"visits": tr.router.len(), "experts": spec.moe.experts, "top_k": spec.moe.top_k});
    }
    if let Some(tp) = teacher {
        let b = std::fs::read(format!("{tp}.layers.f32"))?;
        let all: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let per = toks.len() * shw;
        let nv = sess.plan().visits.len();
        if all.len() != nv * per {
            return Err(bad(format!("teacher {tp}: {} values, expected {nv} visits x {per}", all.len())));
        }
        sess.reset()?;
        let f = |li: usize| all[(li - 1) * per..li * per].to_vec();
        let tt = sess.trace(&toks, Some(&f))?;
        std::fs::write(format!("{out}.teacher.layers.f32"), tt.layer_out.iter().flat_map(|o| f32s(o)).collect::<Vec<u8>>())?;
        if router {
            std::fs::write(format!("{out}.teacher.router.f32"), tt.router.iter().flat_map(|o| f32s(o)).collect::<Vec<u8>>())?;
        }
        nonfinite["teacher_logits"] = json!(nf(&tt.logits));
        nonfinite["teacher_layers"] = json!(tt.layer_out.iter().map(|o| nf(o)).sum::<usize>());
        report["teacher"] = json!({"ref": tp, "positions": report_of(&tt.logits)});
    }
    // Chunk invariance: the prompt again, one token per launch (GDN recurrent path, single-query
    // indexer and reader), against the one-launch trace. The step logits go to
    // `<out>.stepwise.f32` (`[tokens][vocab]`) so the comparison can be redone from the raw values;
    // the summary counts non-finite values per position and takes the largest difference over the
    // finite pairs (f32::max alone would skip a NaN).
    sess.reset()?;
    let (mut max_abs, mut agree, mut step_nf, mut steps) = (Vec::new(), Vec::new(), Vec::new(), Vec::with_capacity(tr.logits.len()));
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    for (p, &tk) in toks.iter().enumerate() {
        let l = sess.step(tk)?;
        let r = &tr.logits[p * v..(p + 1) * v];
        step_nf.push(nf(&l));
        max_abs.push(l.iter().zip(r).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
        agree.push(argmax(&l) == argmax(r));
        steps.extend_from_slice(&l);
    }
    std::fs::write(format!("{out}.stepwise.f32"), f32s(&steps))?;
    nonfinite["stepwise_logits"] = json!(step_nf.iter().sum::<usize>());
    report["stepwise"] = json!({"max_abs_logit_diff": max_abs, "argmax_agree": agree, "nonfinite": step_nf});
    if generate > 0 {
        sess.reset()?;
        let t2 = std::time::Instant::now();
        let mut logits = sess.prefill(&toks)?;
        let prefill_s = t2.elapsed().as_secs_f64();
        let (mut out_ids, t3) = (Vec::new(), std::time::Instant::now());
        for _ in 0..generate {
            let next = argmax(&logits) as u32;
            out_ids.push(next);
            if spec.eos.contains(&next) {
                break;
            }
            logits = sess.step(next)?;
        }
        report["generate"] = json!({"ids": out_ids, "prefill_seconds": prefill_s, "decode_seconds": t3.elapsed().as_secs_f64()});
    }
    let total: u64 = nonfinite.as_object().expect("object").values().filter_map(serde_json::Value::as_u64).sum();
    report["nonfinite"] = nonfinite;
    marks.push(("end", ctx.mem_info()?));
    let (mem, ledger_ok) = qwen4_memory(&marks, &sess, weight_bytes as u64, tmax)?;
    report["memory"] = mem;
    std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
    if total > 0 {
        return Err(bad(format!("{total} non-finite values (counts in {out}.json)")));
    }
    if !ledger_ok {
        return Err(bad("the state ledger differs from the session's buffers (see the json)".into()));
    }
    eprintln!("qwen4-gpu: load {load_s:.0} s, trace {run_s:.2} s, {} weight MiB", weight_bytes >> 20);
    Ok(true)
}

/// `qwen4-draft-ab <target dir> <draft dir> <dump prefix> <out.json> --first p [--step s] <ids...|@file>`:
/// Q4-11 step 2, which target tensor the DFlash2 draft reads, on real weights. `<dump prefix>` is a
/// `qwen4-gpu --dump-layers` run over exactly these ids (a prompt, then from position `p` on the
/// target's own greedy tokens) that captured the layers the arms read. For every `s`-th anchor
/// position `a` in `p..=n - block`, each arm fills the draft context from its features at
/// positions `..a`, proposes a block from the anchor `ids[a]` (CPU reference, f64) and counts the
/// leading proposed tokens equal to `ids[a + 1..]`: what a greedy verify accepts. Arms: the plan's
/// two styles, resolved through `DraftSpec::taps` (the engine's only shift), and attention-input
/// controls at `k` and `k + 2` (a missing and a doubled `+1`). `<out.json>` holds per arm the
/// config ids and the visits read (separately), the mean and histogram of accepted tokens, and
/// every anchor's count and path.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4DraftAb {
    pub target: String,
    pub draft_dir: String,
    pub prefix: String,
    pub out: String,
    pub first: usize,
    pub step: usize,
    pub id_args: Vec<String>,
}

pub(super) fn parse_qwen4_draft_ab_args(a: &[String]) -> std::result::Result<ParsedQwen4DraftAb, CliError> {
    let bad = |m: String| usage_err("qwen4-draft-ab", format!("qwen4-draft-ab: {m}"));
    let mut pos = Vec::<String>::new();
    let (mut first, mut step) = (None::<usize>, 1usize);

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--first") => {
                let v = p.take_value("--first").map_err(bad)?;
                first = Some(v.parse().map_err(|_| bad(format!("first {v}")))?);
            }
            args::Arg::Option("--step") => {
                let v = p.take_value("--step").map_err(bad)?;
                step = v.parse().ok().filter(|&s: &usize| s > 0).ok_or_else(|| bad(format!("step {v}")))?;
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-draft-ab").expect("qwen4-draft-ab registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_arity(&pos_refs, 5, None, spec.usage).map_err(bad)?;
    let first = first.ok_or_else(|| bad("--first (the first generated position) is required".into()))?;
    let mut it = pos.into_iter();
    let target = it.next().expect("arity checked");
    let draft_dir = it.next().expect("arity checked");
    let prefix = it.next().expect("arity checked");
    let out = it.next().expect("arity checked");
    let id_args: Vec<String> = it.collect();
    Ok(ParsedQwen4DraftAb { target, draft_dir, prefix, out, first, step, id_args })
}

pub(super) fn cmd_qwen4_draft_ab(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_draft_ab(parse_qwen4_draft_ab_args(a)?)?)
}

fn run_qwen4_draft_ab(parsed: ParsedQwen4DraftAb) -> Result<bool> {
    use astral_loader::safetensors_set::SafetensorsSet;
    use astral_model::qwen4::draft_ref::{accepted, Bf16Rows, Draft};
    use astral_model::qwen4::plan::TapStyle;
    use astral_model::qwen4::reference::TableRows;
    use astral_model::qwen4::weights::PREFIX;
    use serde_json::json;
    let (target, draft_dir, prefix, out) = (parsed.target.as_str(), parsed.draft_dir.as_str(), parsed.prefix.as_str(), parsed.out.as_str());
    let (first, step) = (parsed.first, parsed.step);
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-draft-ab: {m}"));
    let toks = read_ids(&parsed.id_args)?;
    let t0 = std::time::Instant::now();
    let d = Draft::open(draft_dir)?;
    let s = &d.spec;
    let (h, n, blk) = (s.hidden, toks.len(), s.block);
    if d.target_hidden != h {
        return Err(bad(format!("target feature width {} differs from the draft width {h}", d.target_hidden)));
    }
    if first == 0 || first + blk > n {
        return Err(bad(format!("first {first}: needs 1 <= first and first + {blk} <= {n} tokens")));
    }
    // The target's BF16 embedding rows (anchors, mask) and lm_head.
    let set = SafetensorsSet::open(target)?;
    let emb = format!("{PREFIX}embed_tokens.weight");
    for name in [emb.as_str(), "lm_head.weight"] {
        let t = set.tensor(name).ok_or_else(|| bad(format!("no tensor {name}")))?;
        if t.dtype != "BF16" || t.shape.iter().map(|&x| x as usize).ne([s.vocab, h]) {
            return Err(bad(format!("{name}: {} {:?}, expected BF16 [{}, {h}]", t.dtype, t.shape, s.vocab)));
        }
    }
    let lm_head = Bf16Rows { width: h, data: set.read("lm_head.weight", (s.vocab * h * 2) as u64)? };
    let row = |tok: u32| -> Result<Vec<f64>> {
        let mut b = vec![0u8; 2 * h];
        set.read_range(&emb, (tok as usize * 2 * h) as u64, &mut b)?;
        Ok(Bf16Rows { width: h, data: b }.row(0))
    };
    let mask = row(s.mask_token)?;
    let anchors: Vec<usize> = (first..=n - blk).step_by(step).collect();
    let embeds: Vec<Vec<f64>> = anchors.iter().map(|&a| Ok(d.block_embeds(&row(toks[a])?, &mask))).collect::<Result<_>>()?;
    // One feature column `[n][h]`: a visit's attention input, or the mean of its output streams.
    let load = |kind: &str, visit: u32| -> Result<Vec<f64>> {
        let file = match kind {
            "attn_in" => format!("{prefix}.L{visit}.attn_in.f32"),
            _ => format!("{prefix}.L{visit}.out.f32"),
        };
        let b = std::fs::read(&file).map_err(|e| bad(format!("{file}: {e}")))?;
        let v: Vec<f64> = b.as_chunks::<4>().0.iter().map(|c| f64::from(f32::from_le_bytes(*c))).collect();
        if v.iter().any(|x| !x.is_finite()) {
            return Err(bad(format!("{file}: non-finite values")));
        }
        let st = v.len() / (n * h);
        if st == 0 || v.len() != st * n * h || (kind == "attn_in" && st != 1) {
            return Err(bad(format!("{file}: {} values for {n} tokens of width {h}", v.len())));
        }
        Ok(v.chunks(st * h).flat_map(|r| (0..h).map(move |c| (0..st).map(|k| r[k * h + c]).sum::<f64>() / st as f64)).collect())
    };
    let raw = s.taps(TapStyle::NextAttnInput).config_layer_ids;
    let (next, mean) = (s.taps(TapStyle::NextAttnInput).tap_layer_ids(), s.taps(TapStyle::OutputStreamMean).tap_layer_ids());
    if next.iter().zip(&raw).any(|(a, k)| *a != k + 1) || mean != raw {
        return Err(bad(format!("tap styles must shift the config ids {raw:?} by exactly 1 and 0: {next:?}, {mean:?}")));
    }
    let arms = [
        ("next_attn_input", "attn_in", next),
        ("output_stream_mean", "out_mean", mean),
        ("attn_input_at_k", "attn_in", raw.clone()),
        ("attn_input_at_k_plus_2", "attn_in", raw.iter().map(|k| k + 2).collect::<Vec<u32>>()),
    ];
    let threads = std::thread::available_parallelism().map_or(8, |v| v.get()).min(32);
    let par = |items: &[usize], f: &(dyn Fn(usize) -> Vec<u32> + Sync)| -> Vec<Vec<u32>> {
        let chunk = items.len().div_ceil(threads).max(1);
        std::thread::scope(|sc| {
            let hs: Vec<_> = items.chunks(chunk).map(|c| sc.spawn(move || c.iter().map(|&x| f(x)).collect::<Vec<_>>())).collect();
            hs.into_iter().flat_map(|h| h.join().expect("draft worker panicked")).collect()
        })
    };
    let mut report = Vec::new();
    for (name, kind, visits) in &arms {
        let t1 = std::time::Instant::now();
        let cols: Vec<Vec<f64>> = visits.iter().map(|&l| load(kind, l)).collect::<Result<_>>()?;
        let last = *anchors.last().expect("at least one anchor");
        // Context K/V of positions ..last, independent per position.
        let mut cache = d.new_cache();
        let positions: Vec<usize> = (0..last).collect();
        let kv: Vec<_> = std::thread::scope(|sc| {
            let chunk = positions.len().div_ceil(threads).max(1);
            let hs: Vec<_> = positions
                .chunks(chunk)
                .map(|c| {
                    let (d, cols) = (&d, &cols);
                    sc.spawn(move || c.iter().map(|&j| d.context_kv(&cols.iter().flat_map(|col| col[j * h..(j + 1) * h].iter().copied()).collect::<Vec<f64>>(), j)).collect::<Vec<_>>())
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().expect("context worker panicked")).collect()
        });
        for (k, v) in kv {
            for (li, (k, v)) in k.into_iter().zip(v).enumerate() {
                cache.k[li].push(k);
                cache.v[li].push(v);
            }
        }
        let idx: Vec<usize> = (0..anchors.len()).collect();
        let paths = par(&idx, &|q| {
            let a = anchors[q];
            d.propose(&d.block_at(&cache, a, &embeds[q]), &lm_head, toks[a])
        });
        let acc: Vec<usize> = anchors.iter().zip(&paths).map(|(&a, p)| accepted(p, &toks[a + 1..a + blk])).collect();
        let mut hist = vec![0usize; blk];
        acc.iter().for_each(|&x| hist[x] += 1);
        let m = acc.iter().sum::<usize>() as f64 / acc.len() as f64;
        eprintln!("qwen4-draft-ab: {name} visits {visits:?}: mean accepted {m:.3} over {} anchors ({:.0} s)", acc.len(), t1.elapsed().as_secs_f64());
        report.push(
            json!({"arm": name, "tensor": kind, "config_layer_ids": raw, "visits": visits, "mean_accepted": m, "hist": hist, "accepted": acc, "paths": paths, "seconds": t1.elapsed().as_secs_f64()}),
        );
    }
    let r = json!({"target": target, "draft": draft_dir, "dump": prefix, "tokens": toks, "first": first, "step": step, "block": blk, "anchors": anchors, "arms": report, "seconds": t0.elapsed().as_secs_f64()});
    std::fs::write(out, serde_json::to_string(&r).expect("report serialises"))?;
    Ok(true)
}

/// Kept blocks per token as little-endian u32: the count, then the block indices (ascending).
pub(super) fn kept_u32(kept: &[Vec<u32>]) -> Vec<u8> {
    kept.iter().flat_map(|k| std::iter::once(k.len() as u32).chain(k.iter().copied())).flat_map(u32::to_le_bytes).collect()
}

/// `qwen4-ref <dir> <out> [--no-ple] [--layer l --input f] <ids...|@file>`: the Q4-08 CPU reference on a Qwen4 release checkpoint
/// (f64, ModelOpt NVFP4 experts dequantised, one layer in memory at a time; minutes per token).
/// Writes `<out>.json` (per position the top 10 logits, the log-sum-exp and the next token's NLL;
/// per layer the RMS of the output streams; QSA kept-position counts) and `<out>.logits.f32`
/// (`[tokens][vocab]`, little-endian) and `<out>.layers.f32` (every layer's output streams,
/// `[layers][tokens][streams * hidden]`). `--no-ple` drops the PLE layer (a negative control).
/// `--layer l --input f` (Q4-09b) runs layer l alone from the input streams in `f` (`[tokens][streams *
/// hidden]` f32, e.g. a `qwen4-gpu --dump-layers` input) with an empty state and writes
/// `<out>.layer.f32`, a QSA layer's kept blocks (`<out>.kept.u32`, as `qwen4-gpu`) and `<out>.json`.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4Ref {
    pub dir: String,
    pub out: String,
    pub no_ple: bool,
    pub layer: Option<usize>,
    pub input: Option<String>,
    pub id_args: Vec<String>,
}

pub(super) fn parse_qwen4_ref_args(a: &[String]) -> std::result::Result<ParsedQwen4Ref, CliError> {
    let bad = |m: String| usage_err("qwen4-ref", format!("qwen4-ref: {m}"));
    let mut pos = Vec::<String>::new();
    let (mut no_ple, mut layer, mut input) = (false, None::<usize>, None::<String>);

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--no-ple") => {
                p.expect_no_value("--no-ple").map_err(bad)?;
                no_ple = true;
            }
            args::Arg::Option("--layer") => {
                let v = p.take_value("--layer").map_err(bad)?;
                layer = Some(v.parse().map_err(|_| bad(format!("layer {v}")))?);
            }
            args::Arg::Option("--input") => input = Some(p.take_value("--input").map_err(bad)?.to_string()),
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-ref").expect("qwen4-ref registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_arity(&pos_refs, 3, None, spec.usage).map_err(bad)?;
    if layer.is_some() && input.is_none() {
        return Err(bad("--layer needs --input".into()));
    }
    if input.is_some() && layer.is_none() {
        return Err(bad("--input needs --layer".into()));
    }
    let mut it = pos.into_iter();
    let dir = it.next().expect("arity checked");
    let out = it.next().expect("arity checked");
    let id_args: Vec<String> = it.collect();
    Ok(ParsedQwen4Ref { dir, out, no_ple, layer, input, id_args })
}

pub(super) fn cmd_qwen4_ref(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_ref(parse_qwen4_ref_args(a)?)?)
}

fn run_qwen4_ref(parsed: ParsedQwen4Ref) -> Result<bool> {
    use serde_json::json;
    let (dir, out) = (parsed.dir.as_str(), parsed.out.as_str());
    let ParsedQwen4Ref { no_ple, layer, input, .. } = parsed;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-ref: {m}"));
    let toks: Vec<i64> = read_ids(&parsed.id_args)?.into_iter().map(i64::from).collect();
    let mut ck = astral_model::qwen4::ref_weights::Checkpoint::open(dir)?;
    ck.no_ple = no_ple;
    let t0 = std::time::Instant::now();
    if let Some(li) = layer {
        // Q4-09b: one layer from given input streams (a qwen4-gpu --dump-layers input), empty state.
        let path = input.ok_or_else(|| bad("--layer needs --input".into()))?;
        let b = std::fs::read(&path)?;
        let mut x: Vec<f64> = b.as_chunks::<4>().0.iter().map(|c| f64::from(f32::from_le_bytes(*c))).collect();
        let kept = ck.forward_layer(li, &mut x, &toks)?;
        // Counted after the f32 conversion; the files are still written for diagnosis, then the run fails.
        let nonfinite = x.iter().filter(|&&v| !(v as f32).is_finite()).count();
        std::fs::write(format!("{out}.layer.f32"), x.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect::<Vec<u8>>())?;
        if let Some(k) = kept {
            let c = ck.spec.qsa.compress as usize;
            let blocks: Vec<Vec<u32>> = k
                .iter()
                .enumerate()
                .map(|(p, pos)| {
                    let full = (p + 1) / c * c;
                    let mut v: Vec<u32> = pos.iter().filter(|&&q| q < full).map(|&q| (q / c) as u32).collect();
                    v.dedup();
                    v
                })
                .collect();
            std::fs::write(format!("{out}.kept.u32"), kept_u32(&blocks))?;
        }
        let report = json!({"dir": dir, "layer": li, "input": path, "tokens": toks.len(), "seconds": t0.elapsed().as_secs_f64(), "nonfinite": nonfinite});
        std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
        if nonfinite > 0 {
            return Err(bad(format!("layer {li}: {nonfinite} non-finite output values")));
        }
        eprintln!("qwen4-ref: layer {li} over {} tokens in {:.0} s", toks.len(), t0.elapsed().as_secs_f64());
        return Ok(true);
    }
    let run = ck.forward(&toks, |i| eprintln!("qwen4-ref layer {i} ({:.0} s)", t0.elapsed().as_secs_f64()))?;
    let v = ck.spec.vocab as usize;
    let positions = ref_positions(&run.logits, v, &toks);
    let kept: Vec<_> = run.kept.iter().map(|(li, k)| json!({"layer": li, "kept": k.iter().map(Vec::len).collect::<Vec<_>>()})).collect();
    // NaN / Inf gate: counted in the f32 values written (a NaN, an infinity or an f64 beyond the f32
    // range); the files are written for diagnosis and the run then fails.
    let nf = |v: &[f64]| v.iter().filter(|&&x| !(x as f32).is_finite()).count();
    let (nf_logits, nf_layers) = (nf(&run.logits), run.layer_out.iter().map(|o| nf(o)).sum::<usize>());
    let report = json!({"dir": dir, "no_ple": no_ple, "tokens": toks, "seconds": t0.elapsed().as_secs_f64(), "positions": positions, "layer_rms": run.layer_rms, "qsa_kept": kept,
                        "nonfinite": {"logits": nf_logits, "layers": nf_layers}});
    std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
    let bytes: Vec<u8> = run.logits.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
    std::fs::write(format!("{out}.logits.f32"), bytes)?;
    let layers: Vec<u8> = run.layer_out.iter().flatten().flat_map(|&x| (x as f32).to_le_bytes()).collect();
    std::fs::write(format!("{out}.layers.f32"), layers)?;
    if nf_logits + nf_layers > 0 {
        return Err(bad(format!("{nf_logits} non-finite logits, {nf_layers} non-finite layer values")));
    }
    eprintln!("qwen4-ref: {} tokens in {:.0} s", toks.len(), t0.elapsed().as_secs_f64());
    Ok(true)
}

/// Per position of a reference run: the token, the 10 largest logits, the log-sum-exp and the next token's NLL.
pub(super) fn ref_positions(logits: &[f64], v: usize, toks: &[i64]) -> Vec<serde_json::Value> {
    use serde_json::json;
    let mut positions = Vec::new();
    for (p, l) in logits.chunks(v).enumerate() {
        let mx = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = mx + l.iter().map(|x| (x - mx).exp()).sum::<f64>().ln();
        let mut idx: Vec<usize> = (0..v).collect();
        idx.select_nth_unstable_by(10, |&a, &b| l[b].total_cmp(&l[a]));
        let mut top = idx[..10].to_vec();
        top.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        let next = toks.get(p + 1).map(|&n| lse - l[n as usize]);
        positions.push(json!({"token": toks[p], "top": top.iter().map(|&i| json!([i, l[i]])).collect::<Vec<_>>(), "logsumexp": lse, "next_nll": next}));
    }
    positions
}

/// `qwen4-loop-ref <dir> <loop dir> <out> [--passes T] [--anchor-only] [--s-hat rms_match|mul_ref_rms] [--router] <ids...|@file>`:
/// LQ-R00, the CPU reference (f64) of the looped trunk with the Looped-Qwen4 checkpoint in `<loop dir>`
/// (`ckpt_best.json`, `ckpt_best.safetensors`). T defaults to the checkpoint's `num_passes`. Writes
/// `<out>.logits.f32`, `<out>.layers.f32` (each visit's output streams, `[visits][tokens][streams * hidden]`)
/// and `<out>.json` (the plan, per position the top 10 and the next token's NLL, each visit's output RMS).
///
/// `--router` (LQ-R02b): also `<out>.router.f64`, the router logits of every visit and token, `[visits][tokens][experts]`.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4LoopRef {
    pub dir: String,
    pub loop_dir: String,
    pub out: String,
    pub passes: Option<u32>,
    pub ablation: astral_model::qwen4::loop_ref::Ablation,
    pub s_hat: Option<astral_model::qwen4::loop_ref::SHatMode>,
    pub router: bool,
    pub id_args: Vec<String>,
}

pub(super) fn parse_qwen4_loop_ref_args(a: &[String]) -> std::result::Result<ParsedQwen4LoopRef, CliError> {
    use astral_model::qwen4::loop_ref::{Ablation, SHatMode};
    let bad = |m: String| usage_err("qwen4-loop-ref", format!("qwen4-loop-ref: {m}"));
    let mut pos = Vec::<String>::new();
    let (mut passes, mut ablation, mut s_hat, mut router) = (None::<u32>, Ablation::None, None::<SHatMode>, false);

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--anchor-only") => {
                p.expect_no_value("--anchor-only").map_err(bad)?;
                ablation = Ablation::AnchorOnly;
            }
            args::Arg::Option("--router") => {
                p.expect_no_value("--router").map_err(bad)?;
                router = true;
            }
            args::Arg::Option("--passes") => {
                let v = p.take_value("--passes").map_err(bad)?;
                passes = Some(v.parse().ok().filter(|&n: &u32| n > 0).ok_or_else(|| bad(format!("passes {v} (must be >= 1)")))?);
            }
            args::Arg::Option("--s-hat") => {
                let v = p.take_value("--s-hat").map_err(bad)?;
                s_hat = Some(SHatMode::parse(v).map_err(bad)?);
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-loop-ref").expect("qwen4-loop-ref registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_arity(&pos_refs, 4, None, spec.usage).map_err(bad)?;
    let mut it = pos.into_iter();
    let dir = it.next().expect("arity checked");
    let loop_dir = it.next().expect("arity checked");
    let out = it.next().expect("arity checked");
    let id_args: Vec<String> = it.collect();
    Ok(ParsedQwen4LoopRef { dir, loop_dir, out, passes, ablation, s_hat, router, id_args })
}

pub(super) fn cmd_qwen4_loop_ref(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_loop_ref(parse_qwen4_loop_ref_args(a)?)?)
}

fn run_qwen4_loop_ref(parsed: ParsedQwen4LoopRef) -> Result<bool> {
    use astral_model::qwen4::loop_ref::LoopRef;
    use serde_json::json;
    let (dir, loop_dir, out) = (parsed.dir.as_str(), parsed.loop_dir.as_str(), parsed.out.as_str());
    let ParsedQwen4LoopRef { passes, ablation, s_hat, router, .. } = parsed;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-loop-ref: {m}"));
    let toks: Vec<i64> = read_ids(&parsed.id_args)?.into_iter().map(i64::from).collect();
    let ck = astral_model::qwen4::ref_weights::Checkpoint::open(dir)?;
    let mut lr = LoopRef::open(loop_dir)?;
    if let Some(m) = s_hat {
        lr.cfg.s_hat = m;
    }
    let passes = passes.unwrap_or(lr.cfg.num_passes);
    let plan = astral_model::qwen4::plan::ExecutionPlan::looped(&ck.spec, lr.cfg.core.clone(), passes).map_err(bad)?;
    let t0 = std::time::Instant::now();
    if router {
        astral_model::qwen4::model_ref::start_route_dump();
    }
    let run = ck.forward_looped(&lr, &plan, ablation, &toks, |l| eprintln!("qwen4-loop-ref layer {l} ({:.0} s)", t0.elapsed().as_secs_f64()));
    let route = astral_model::qwen4::model_ref::take_route_dump();
    let run = run?;
    let v = ck.spec.vocab as usize;
    let kept: Vec<_> = run.kept.iter().map(|(vi, k)| json!({"visit": vi, "kept": k.iter().map(Vec::len).collect::<Vec<_>>()})).collect();
    let nf = |x: &[f64]| x.iter().filter(|&&y| !(y as f32).is_finite()).count();
    let (nf_logits, nf_layers) = (nf(&run.logits), run.layer_out.iter().map(|o| nf(o)).sum::<usize>());
    let mut report = json!({"dir": dir, "loop_dir": loop_dir, "passes": passes, "ablation": format!("{ablation:?}"), "s_hat_mode": lr.cfg.s_hat.name(),
                        "core": [lr.cfg.core.start, lr.cfg.core.end], "mixer_layers": lr.cfg.mixer_layers, "zero_lora_b": lr.zero_lora_b,
                        "plan_fingerprint": format!("{:016x}", plan.fingerprint()), "visit_layers": plan.visits.iter().map(|x| x.weight_layer).collect::<Vec<_>>(),
                        "tokens": toks, "seconds": t0.elapsed().as_secs_f64(), "positions": ref_positions(&run.logits, v, &toks), "layer_rms": run.layer_rms,
                        "qsa_kept": kept, "nonfinite": {"logits": nf_logits, "layers": nf_layers}});
    if router {
        report["router"] = json!({"visits": plan.visits.len(), "experts": ck.spec.moe.experts, "top_k": ck.spec.moe.top_k});
    }
    std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
    let bytes: Vec<u8> = run.logits.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
    std::fs::write(format!("{out}.logits.f32"), bytes)?;
    let layers: Vec<u8> = run.layer_out.iter().flatten().flat_map(|&x| (x as f32).to_le_bytes()).collect();
    std::fs::write(format!("{out}.layers.f32"), layers)?;
    if router {
        // LQ-R02b: one row of router logits per visit and token, `[visits][tokens][experts]`, in f64.
        let want = plan.visits.len() * toks.len() * ck.spec.moe.experts as usize;
        if route.len() != want {
            return Err(bad(format!("router dump of {} values, expected {want}", route.len())));
        }
        std::fs::write(format!("{out}.router.f64"), route.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    if nf_logits + nf_layers > 0 {
        return Err(bad(format!("{nf_logits} non-finite logits, {nf_layers} non-finite visit values")));
    }
    eprintln!("qwen4-loop-ref: T = {passes}, {} visits, {} tokens in {:.0} s", plan.visits.len(), toks.len(), t0.elapsed().as_secs_f64());
    Ok(true)
}

/// `qwen4-txn <dir> <out> [--capacity n] [--kmax K] [--tail n] [--arms txn,gdn,ple,replay] [--loop <dir> [--passes T]] [--state-commit] <ids...|@file>`:
/// Q4-12, the device state transaction on real weights (P0). Reference: prefill the prompt, then
/// plain greedy steps; `<out>.ref.f32` holds the prefill logits and each step's (`[rows][vocab]`;
/// reference token `g[i]` is row `i`'s argmax, the first maximum). Each arm (`txn`, or a
/// [`TxnFault`]: `gdn`, `ple`, `replay`) resets, prefills, then for each k in 1..=K runs one round
/// it rolls back (j = k / 2) and rounds j = 0..=k it commits: verify the anchor `g[q]` and k drafts
/// (`g[q + i]`, except draft j + 1: row `q + j + 1`'s second choice, the largest logit at another
/// index), commit j. Rows 0..=j of every verify (the ones with a reference row) and then `--tail`
/// plain steps go to `<out>.<arm>.rows.f32`. `<out>.json` lists per round the boundary, k, j, the
/// tokens, the greedy acceptance read from the rows, and whether each row equals its reference bit
/// for bit. The `txn` arm must match everywhere; each fault arm must not. `--loop <dir> [--passes T]`
/// (LQ-R02): the same on the looped trunk; the arm `pass` restores only the trunk visits' GDN slots.
/// `--state-commit` (LQ-PW05): every arm commits state-only ([`CommitMode::StateOnly`]; without it every arm replays,
/// whatever the session default); two more fault arms:
/// `overrun` (the state updates of one row more than kept) and `hist` (the PLE token history not advanced).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4Txn {
    pub dir: String,
    pub out: String,
    pub capacity: u32,
    pub kmax: usize,
    pub tail: usize,
    pub arms: Vec<(String, astral_model::qwen4::session::TxnFault)>,
    pub loop_dir: Option<String>,
    pub passes: Option<u32>,
    pub state_commit: bool,
    pub id_args: Vec<String>,
}

pub(super) fn parse_qwen4_txn_args(a: &[String]) -> std::result::Result<ParsedQwen4Txn, CliError> {
    use astral_model::qwen4::session::TxnFault;
    let bad = |m: String| usage_err("qwen4-txn", format!("qwen4-txn: {m}"));
    let mut pos = Vec::<String>::new();
    let (mut capacity, mut kmax, mut tail, mut arms_str) = (0u32, 7usize, 8usize, "txn,gdn,ple,replay".to_string());
    let (mut loop_dir, mut passes) = (None::<String>, None::<u32>);
    let mut state_commit = false;

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--state-commit") => {
                p.expect_no_value("--state-commit").map_err(bad)?;
                state_commit = true;
            }
            args::Arg::Option("--capacity") => {
                let v = p.take_value("--capacity").map_err(bad)?;
                capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?;
            }
            args::Arg::Option("--loop") => loop_dir = Some(p.take_value("--loop").map_err(bad)?.to_string()),
            args::Arg::Option("--passes") => {
                let v = p.take_value("--passes").map_err(bad)?;
                passes = Some(v.parse().ok().filter(|&n: &u32| n > 0).ok_or_else(|| bad(format!("passes {v} (must be >= 1)")))?);
            }
            args::Arg::Option("--kmax") => {
                let v = p.take_value("--kmax").map_err(bad)?;
                kmax = v.parse().ok().filter(|k| (1..=15).contains(k)).ok_or_else(|| bad(format!("kmax {v} (1..=15)")))?;
            }
            args::Arg::Option("--tail") => {
                let v = p.take_value("--tail").map_err(bad)?;
                tail = v.parse().map_err(|_| bad(format!("tail {v}")))?;
            }
            args::Arg::Option("--arms") => arms_str = p.take_value("--arms").map_err(bad)?.to_string(),
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-txn").expect("qwen4-txn registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_arity(&pos_refs, 3, None, spec.usage).map_err(bad)?;
    if passes.is_some() && loop_dir.is_none() {
        return Err(bad("--passes needs --loop".into()));
    }
    let arms: Vec<(String, TxnFault)> = arms_str
        .split(',')
        .map(|a| {
            let f = match a {
                "txn" => TxnFault::None,
                "gdn" => TxnFault::SkipGdnRestore,
                "ple" => TxnFault::SkipPleRestore,
                "replay" => TxnFault::SkipReplay,
                "pass" => TxnFault::SkipExtraPassRestore,
                "overrun" if state_commit => TxnFault::StateOverrun,
                "hist" if state_commit => TxnFault::SkipPleHistory,
                _ => return Err(bad(format!("arm {a}{}", if state_commit { "" } else { " (overrun and hist need --state-commit)" }))),
            };
            Ok((a.to_string(), f))
        })
        .collect::<std::result::Result<_, _>>()?;
    let mut it = pos.into_iter();
    let dir = it.next().expect("arity checked");
    let out = it.next().expect("arity checked");
    let id_args: Vec<String> = it.collect();
    Ok(ParsedQwen4Txn { dir, out, capacity, kmax, tail, arms, loop_dir, passes, state_commit, id_args })
}

pub(super) fn cmd_qwen4_txn(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_txn(parse_qwen4_txn_args(a)?)?)
}

fn run_qwen4_txn(parsed: ParsedQwen4Txn) -> Result<bool> {
    use astral_model::qwen4::session::{CommitMode, LoopWeights, Session, TxnFault, Weights};
    use serde_json::json;
    use std::io::Write;
    let (dir, out) = (parsed.dir.as_str(), parsed.out.as_str());
    let ParsedQwen4Txn { capacity, kmax, tail, arms, loop_dir, passes, state_commit, .. } = parsed;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-txn: {m}"));
    let prompt = read_ids(&parsed.id_args)?;
    // The rounds: (k, j, rolled back), and the reference tokens they consume.
    let rounds: Vec<(usize, usize, bool)> = (1..=kmax).flat_map(|k| std::iter::once((k, k / 2, true)).chain((0..=k).map(move |j| (k, j, false)))).collect();
    let consumed: usize = rounds.iter().filter(|r| !r.2).map(|r| r.1 + 1).sum();
    let nref = consumed + kmax + tail + 2;
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let mut marks = vec![("context", ctx.mem_info()?)];
    let t0 = std::time::Instant::now();
    let w = Weights::load(&ctx, std::path::Path::new(dir), |l| eprintln!("qwen4-txn: layer {l} loaded ({:.0} s)", t0.elapsed().as_secs_f64()))?;
    let weight_bytes = w.bytes as u64;
    marks.push(("weights", ctx.mem_info()?));
    let c = w.spec.qsa.compress;
    let need = (prompt.len() + nref + 1) as u32;
    let cap = capacity.max(need).next_multiple_of(c);
    // LQ-R02: the same transaction on the looped trunk of --loop at --passes.
    let (mut sess, loop_info) = match &loop_dir {
        None => (Session::new(&ctx, w, cap, 128, kmax + 1)?, serde_json::Value::Null),
        Some(d) => {
            let lr = astral_model::qwen4::loop_ref::LoopRef::open(d)?;
            let t = passes.unwrap_or(lr.cfg.num_passes);
            let lw = LoopWeights::upload(&ctx, &lr, t)?;
            let s = Session::new_looped(&ctx, w, lw, cap, 128, kmax + 1, astral_model::qwen4::memory::INDEXER_SCORE_BYTES)?;
            (s, json!({"dir": d, "passes": t, "core": [lr.cfg.core.start, lr.cfg.core.end], "mixer_layers": lr.cfg.mixer_layers}))
        }
    };
    // Explicit either way, so that the arms do not depend on ASTRAL_STATE_COMMIT or the session default.
    sess.set_commit_mode(if state_commit { CommitMode::StateOnly } else { CommitMode::Replay })?;
    marks.push(("session", ctx.mem_info()?));
    let v = sess.w.spec.vocab as usize;
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let second = |l: &[f32]| {
        let a = argmax(l);
        l.iter().enumerate().filter(|&(i, _)| i != a).fold((usize::MAX, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 || b.0 == usize::MAX { (i, x) } else { b }).0
    };
    let same = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let bytes = |l: &[f32]| -> Vec<u8> { l.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let nf = |l: &[f32]| l.iter().filter(|x| !x.is_finite()).count();
    // Reference: plain greedy decoding.
    let t1 = std::time::Instant::now();
    let mut refs: Vec<Vec<f32>> = vec![sess.prefill(&prompt)?];
    let prefill_s = t1.elapsed().as_secs_f64();
    let mut g: Vec<u32> = Vec::with_capacity(nref);
    let t2 = std::time::Instant::now();
    while refs.len() < nref {
        let next = argmax(refs.last().expect("prefill row")) as u32;
        g.push(next);
        refs.push(sess.step(next)?);
    }
    g.push(argmax(refs.last().expect("rows")) as u32);
    let step_s = t2.elapsed().as_secs_f64() / (nref - 1) as f64;
    let mut f = std::fs::File::create(format!("{out}.ref.f32"))?;
    for r in &refs {
        f.write_all(&bytes(r))?;
    }
    drop(f);
    let ref_nonfinite: usize = refs.iter().map(|r| nf(r)).sum();
    let mut arm_reports = serde_json::Map::new();
    let mut all_ok = ref_nonfinite == 0;
    for (name, fault) in &arms {
        sess.reset()?;
        sess.fault = *fault;
        let l0 = sess.prefill(&prompt)?;
        let mut f = std::fs::File::create(format!("{out}.{name}.rows.f32"))?;
        let (mut q, mut reps, mut mism, mut nonfinite) = (0usize, Vec::new(), 0usize, nf(&l0));
        for &(k, j, rb) in &rounds {
            let start = sess.committed();
            let mut toks = vec![g[q]];
            for i in 1..=k {
                toks.push(if i == j + 1 { second(&refs[q + i]) as u32 } else { g[q + i] });
            }
            let tv = std::time::Instant::now();
            let rows = sess.verify(&toks)?;
            let verify_ms = tv.elapsed().as_secs_f64() * 1e3;
            let eq: Vec<bool> = (0..=j).map(|i| same(&rows[i * v..(i + 1) * v], &refs[q + 1 + i])).collect();
            for i in 0..=j {
                let r = &rows[i * v..(i + 1) * v];
                nonfinite += nf(r);
                f.write_all(&bytes(r))?;
            }
            let mut acc = 0;
            while acc < k && argmax(&rows[acc * v..(acc + 1) * v]) as u32 == toks[acc + 1] {
                acc += 1;
            }
            let bonus = argmax(&rows[acc * v..(acc + 1) * v]) as u32;
            let tc = std::time::Instant::now();
            if rb {
                sess.rollback()?;
            } else {
                sess.commit(j)?;
                q += j + 1;
            }
            let commit_ms = tc.elapsed().as_secs_f64() * 1e3;
            mism += eq.iter().filter(|&&e| !e).count();
            reps.push(json!({"start": start, "k": k, "j": j, "rollback": rb, "tokens": toks, "accepted": acc, "bonus": bonus,
                             "rows_equal": eq, "committed": sess.committed(), "verify_ms": verify_ms, "commit_ms": commit_ms}));
        }
        let mut tail_eq = Vec::with_capacity(tail);
        for _ in 0..tail {
            let l = sess.step(g[q])?;
            nonfinite += nf(&l);
            f.write_all(&bytes(&l))?;
            tail_eq.push(same(&l, &refs[q + 1]));
            q += 1;
        }
        drop(f);
        mism += tail_eq.iter().filter(|&&e| !e).count();
        let prefill_equal = same(&l0, &refs[0]);
        let pass = prefill_equal && mism == 0 && nonfinite == 0;
        all_ok &= if *fault == TxnFault::None { pass } else { nonfinite == 0 && mism > 0 };
        eprintln!("qwen4-txn: arm {name}: {mism} rows differ from the reference");
        let arm = json!({"fault": format!("{fault:?}"), "prefill_equal": prefill_equal, "rounds": reps, "tail_equal": tail_eq,
                         "rows_differing": mism, "nonfinite": nonfinite, "pass": pass, "end": sess.committed()});
        arm_reports.insert(name.clone(), arm);
    }
    marks.push(("end", ctx.mem_info()?));
    let (mem, ledger_ok) = qwen4_memory(&marks, &sess, weight_bytes, 128)?;
    let report = json!({"dir": dir, "prompt": prompt, "capacity": cap, "kmax": kmax, "tail": tail, "tmax": 128, "lmax": kmax + 1, "memory": mem,
                        "plan_fingerprint": format!("{:016x}", sess.plan().fingerprint()), "snapshot_bytes": sess.snapshot_bytes(),
                        "commit_mode": format!("{:?}", sess.commit_mode()), "record_bytes": sess.record_bytes(),
                        "loop": loop_info, "visits": sess.plan().visits.len(),
                        "reference": {"rows": refs.len(), "tokens": g, "prefill_seconds": prefill_s, "step_seconds": step_s, "nonfinite": ref_nonfinite},
                        "arms": arm_reports, "load_seconds": t1.duration_since(t0).as_secs_f64(), "ok": all_ok});
    std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
    if !all_ok {
        return Err(bad("an arm did not behave as required (see the json)".into()));
    }
    if !ledger_ok {
        return Err(bad("the state ledger differs from the session's buffers (see the json)".into()));
    }
    eprintln!("qwen4-txn: {} rounds per arm, arms {:?} as required", rounds.len(), arms.iter().map(|a| &a.0).collect::<Vec<_>>());
    Ok(true)
}

/// `qwen4-mtp <dir> <out> [--depth k] [--hnorm global|stream] <ids...|@file>`: Q4-13M, the native MTP draft on the GPU
/// session (P0, tmax 128). The prompt is prefilled (launches of 128) with the MTP block attached, so every prompt
/// position enters the block; the greedy next token is the anchor and the block drafts `k` tokens after it
/// ([`Session::propose_mtp`]). Writes `<out>.h.f32` (the prompt's final trunk streams, `[tokens][streams *
/// hidden]`), `<out>.mtp.f32` (each draft step's logits, `[k][vocab]`) and `<out>.json` (ids, anchor, drafts, the
/// hidden norm, bytes, the memory ledger). `qwen4-mtp-ref` recomputes the steps on the CPU from those streams. Any
/// NaN or infinity in what is written fails the run after writing.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4Mtp {
    pub dir: String,
    pub out: String,
    pub depth: usize,
    pub hnorm: astral_model::qwen4::mtp_ref::HNorm,
    pub id_args: Vec<String>,
}

pub(super) fn parse_qwen4_mtp_args(a: &[String]) -> std::result::Result<ParsedQwen4Mtp, CliError> {
    use astral_model::qwen4::mtp_ref::HNorm;
    let bad = |m: String| usage_err("qwen4-mtp", format!("qwen4-mtp: {m}"));
    let mut pos = Vec::<String>::new();
    let (mut depth, mut hnorm) = (3usize, HNorm::Global);

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--depth") => {
                let v = p.take_value("--depth").map_err(bad)?;
                depth = v.parse().ok().filter(|&x: &usize| x > 0).ok_or_else(|| bad(format!("depth {v}")))?;
            }
            args::Arg::Option("--hnorm") => {
                let v = p.take_value("--hnorm").map_err(bad)?;
                hnorm = HNorm::parse(v).ok_or_else(|| bad(format!("hnorm {v} (global or stream)")))?;
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-mtp").expect("qwen4-mtp registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_arity(&pos_refs, 3, None, spec.usage).map_err(bad)?;
    let mut it = pos.into_iter();
    let dir = it.next().expect("arity checked");
    let out = it.next().expect("arity checked");
    let id_args: Vec<String> = it.collect();
    Ok(ParsedQwen4Mtp { dir, out, depth, hnorm, id_args })
}

pub(super) fn cmd_qwen4_mtp(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_mtp(parse_qwen4_mtp_args(a)?)?)
}

fn run_qwen4_mtp(parsed: ParsedQwen4Mtp) -> Result<bool> {
    use astral_model::qwen4::session::{Session, Weights};
    use serde_json::json;
    use std::time::Instant;
    let (dir, out) = (parsed.dir.as_str(), parsed.out.as_str());
    let (depth, hnorm) = (parsed.depth, parsed.hnorm);
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-mtp: {m}"));
    let ids = read_ids(&parsed.id_args)?;
    let tmax = 128usize;
    if ids.is_empty() {
        return Err(bad("no ids".into()));
    }
    let argmax = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32;
    let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let mut marks = vec![("context", ctx.mem_info()?)];
    let t0 = Instant::now();
    let w = Weights::load(&ctx, std::path::Path::new(dir), |_| {})?;
    let weight_bytes = w.bytes as u64;
    marks.push(("weights", ctx.mem_info()?));
    let cap = ((ids.len() + depth + 2) as u32).next_multiple_of(w.spec.qsa.compress);
    let mut sess = Session::new(&ctx, w, cap, tmax, depth + 1)?;
    marks.push(("session", ctx.mem_info()?));
    let load_s = t0.elapsed().as_secs_f64();
    let ta = Instant::now();
    let mtp_bytes = sess.attach_mtp(hnorm, depth)?;
    let attach_s = ta.elapsed().as_secs_f64();
    marks.push(("draft", ctx.mem_info()?));
    let (mut l, mut h) = (Vec::new(), Vec::new());
    for chunk in ids.chunks(tmax) {
        l = sess.prefill(chunk)?;
        h.extend(sess.mtp_trunk_rows(chunk.len())?);
    }
    let anchor = argmax(&l);
    let mut logits = Vec::new();
    let tp = Instant::now();
    let drafts = sess.propose_mtp(anchor, depth, Some(&mut logits))?;
    let propose_ms = tp.elapsed().as_secs_f64() * 1e3;
    marks.push(("end", ctx.mem_info()?));
    let (mem, ledger_ok) = qwen4_memory(&marks, &sess, weight_bytes, tmax)?;
    let nonfinite = h.iter().chain(&logits).filter(|x| !x.is_finite()).count();
    let (_, _, mw, msb) = sess.mtp_info().ok_or_else(|| bad("MTP draft not attached".into()))?;
    std::fs::write(format!("{out}.h.f32"), f32s(&h))?;
    std::fs::write(format!("{out}.mtp.f32"), f32s(&logits))?;
    let report = json!({"dir": dir, "ids": ids, "anchor": anchor, "drafts": drafts, "depth": depth, "hnorm": hnorm.name(), "experts": "nvfp4",
                        "capacity": cap, "tmax": tmax, "streams": sess.w.spec.hc.streams, "hidden": sess.w.spec.hidden, "vocab": sess.w.spec.vocab,
                        "load_seconds": load_s, "attach_seconds": attach_s, "propose_ms": propose_ms, "mtp_bytes": mtp_bytes, "mtp_weight_bytes": mw,
                        "mtp_state_bytes": msb, "nonfinite": nonfinite, "memory": mem});
    std::fs::write(format!("{out}.json"), serde_json::to_string(&report).expect("report serialises"))?;
    eprintln!("qwen4-mtp: anchor {anchor}, drafts {drafts:?} ({hnorm:?}, {propose_ms:.2} ms)");
    if nonfinite > 0 || !ledger_ok {
        return Err(bad(format!("{nonfinite} non-finite values, ledger match {ledger_ok} (see the json)")));
    }
    Ok(true)
}

/// `qwen4-mtp-ref <dir> <gpu out> [--experts nvfp4|bf16]`: Q4-13M, the CPU reference (f64) of a `qwen4-mtp` run. The
/// MTP block takes the prompt's pairs (the GPU run's final trunk streams of position i from `<gpu out>.h.f32`, the
/// embedding of token i + 1), then the run's anchor and drafts one step each (the first on the trunk's last
/// streams, later ones on the block's own output, each consuming the GPU's previous draft); each step's logits go
/// through `lm_head`. `--experts`: the MTP experts as the GPU loads them (`nvfp4`, default) or as released (`bf16`).
/// Writes `<gpu out>.ref_<experts>.f64` (`[k][vocab]`) and `<gpu out>.ref_<experts>.json`: per step the largest
/// |GPU - CPU| logit difference, the largest |CPU| logit, the CPU's argmax, whether the GPU's draft equals it, and the
/// GPU draft's rank and logit gap in the CPU's logits.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ParsedQwen4MtpRef {
    pub dir: String,
    pub gpu_out: String,
    pub experts: astral_model::qwen4::ref_weights::MtpExperts,
}

pub(super) fn parse_qwen4_mtp_ref_args(a: &[String]) -> std::result::Result<ParsedQwen4MtpRef, CliError> {
    use astral_model::qwen4::ref_weights::MtpExperts;
    let bad = |m: String| usage_err("qwen4-mtp-ref", format!("qwen4-mtp-ref: {m}"));
    let mut pos = Vec::<String>::new();
    let mut experts = MtpExperts::Nvfp4;

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(v) => pos.push(v.to_string()),
            args::Arg::Option("--experts") => {
                let v = p.take_value("--experts").map_err(bad)?;
                experts = match v {
                    "nvfp4" => MtpExperts::Nvfp4,
                    "bf16" => MtpExperts::Bf16,
                    _ => return Err(bad(format!("experts {v} (nvfp4 or bf16)"))),
                };
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let spec = help::find_command("qwen4-mtp-ref").expect("qwen4-mtp-ref registered");
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    args::validate_exact_arity(&pos_refs, 2, spec.usage).map_err(bad)?;
    let mut it = pos.into_iter();
    let dir = it.next().expect("arity checked");
    let gpu_out = it.next().expect("arity checked");
    Ok(ParsedQwen4MtpRef { dir, gpu_out, experts })
}

pub(super) fn cmd_qwen4_mtp_ref(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_mtp_ref(parse_qwen4_mtp_ref_args(a)?)?)
}

fn run_qwen4_mtp_ref(parsed: ParsedQwen4MtpRef) -> Result<bool> {
    use astral_model::qwen4::mtp_ref::HNorm;
    use astral_model::qwen4::ref_weights::{Checkpoint, MtpExperts};
    use serde_json::{json, Value};
    use std::time::Instant;
    let (dir, gpu_out, experts) = (parsed.dir.as_str(), parsed.gpu_out.as_str(), parsed.experts);
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-mtp-ref: {m}"));
    let ename = if experts == MtpExperts::Nvfp4 { "nvfp4" } else { "bf16" };
    let j: Value = serde_json::from_slice(&std::fs::read(format!("{gpu_out}.json"))?).map_err(|e| bad(format!("{gpu_out}.json: {e}")))?;
    let u32s =
        |k: &str| -> Result<Vec<u32>> { j[k].as_array().ok_or_else(|| bad(format!("json {k}")))?.iter().map(|x| x.as_u64().map(|v| v as u32).ok_or_else(|| bad(format!("json {k}")))).collect() };
    let (ids, drafts) = (u32s("ids")?, u32s("drafts")?);
    let anchor = j["anchor"].as_u64().ok_or_else(|| bad("json anchor".into()))? as u32;
    let norm = j["hnorm"].as_str().and_then(HNorm::parse).ok_or_else(|| bad("json hnorm".into()))?;
    let t0 = Instant::now();
    let ck = Checkpoint::open(dir)?;
    let mtp = ck.mtp(experts)?;
    let (sh, v) = (mtp.dims.streams * mtp.dims.hidden, ck.spec.vocab as usize);
    let f32_file = |p: String| -> Result<Vec<f32>> { Ok(std::fs::read(&p)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()) };
    let h: Vec<f64> = f32_file(format!("{gpu_out}.h.f32"))?.into_iter().map(f64::from).collect();
    let gl = f32_file(format!("{gpu_out}.mtp.f32"))?;
    let (n, k) = (ids.len(), drafts.len());
    if n == 0 || h.len() != n * sh || gl.len() != k * v {
        return Err(bad(format!("{} streams values for {n} tokens, {} logits for {k} drafts", h.len(), gl.len())));
    }
    let toks: Vec<i64> = ids.iter().map(|&t| i64::from(t)).collect();
    let mut st = mtp.new_state();
    if n > 1 {
        mtp.forward(&mut st, &h[..(n - 1) * sh], &ck.embed_rows(&toks[1..])?, norm)?;
    }
    let (mut hcur, mut tok) = (h[(n - 1) * sh..].to_vec(), anchor);
    let (mut all, mut steps) = (Vec::with_capacity(k * v), Vec::with_capacity(k));
    for (step, &d) in drafts.iter().enumerate() {
        let r = mtp.forward(&mut st, &hcur, &ck.embed_rows(&[i64::from(tok)])?, norm)?;
        let lg = ck.lm_head_logits(&r.hidden)?;
        let g = &gl[step * v..(step + 1) * v];
        let maxdiff = lg.iter().zip(g).map(|(a, &b)| if b.is_finite() { (a - f64::from(b)).abs() } else { f64::INFINITY }).fold(0.0, f64::max);
        let maxabs = lg.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let am = lg.iter().enumerate().fold((0usize, f64::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        let rank = lg.iter().filter(|&&x| x > lg[d as usize]).count();
        steps.push(json!({"step": step + 1, "input_token": tok, "gpu_draft": d, "cpu_argmax": am, "equal": am == d as usize, "gpu_draft_rank": rank,
                          "gap": lg[am] - lg[d as usize], "max_abs_diff": maxdiff, "max_abs_cpu": maxabs, "relative": maxdiff / maxabs.max(1.0)}));
        all.extend_from_slice(&lg);
        hcur = r.out;
        tok = d;
    }
    std::fs::write(format!("{gpu_out}.ref_{ename}.f64"), all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    let report = json!({"dir": dir, "gpu": gpu_out, "experts": ename, "hnorm": norm.name(), "tokens": n, "steps": steps, "seconds": t0.elapsed().as_secs_f64()});
    std::fs::write(format!("{gpu_out}.ref_{ename}.json"), serde_json::to_string(&report).expect("report serialises"))?;
    eprintln!("qwen4-mtp-ref: {k} steps ({ename}, {:?}) in {:.0} s", norm, t0.elapsed().as_secs_f64());
    Ok(true)
}

#[derive(Debug, PartialEq)]
pub(super) enum IqPlanesSpec {
    Env,
    Preset(&'static astral_core::settings::Preset),
}

#[derive(Debug, PartialEq)]
pub(super) struct ParsedQwen4Inspect {
    pub dir: String,
    pub caps: Vec<u64>,
    pub chunk: Option<u64>,
    pub verify: u64,
    pub iq_planes: Option<IqPlanesSpec>,
}

pub(super) fn parse_qwen4_inspect_args(a: &[String]) -> std::result::Result<ParsedQwen4Inspect, CliError> {
    let bad = |m: String| usage_err("qwen4-inspect", format!("qwen4-inspect: {m}"));
    let mut dir = None::<String>;
    let (mut caps, mut chunk, mut verify) = (vec![8192u64, 32_768, 131_072, 204_800], None::<u64>, 16u64);
    let mut iq_planes = None::<IqPlanesSpec>;

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(pos) => {
                if dir.is_some() {
                    return Err(bad(format!("unexpected argument {pos}")));
                }
                dir = Some(pos.to_string());
            }
            args::Arg::Option("--capacity") => {
                let v = p.take_value("--capacity").map_err(bad)?;
                caps = v.split(',').map(|s| s.parse::<u64>().map_err(|_| bad(format!("--capacity: {s:?} is not a number")))).collect::<std::result::Result<Vec<_>, _>>()?;
            }
            args::Arg::Option("--chunk") => {
                let v = p.take_value("--chunk").map_err(bad)?;
                let n = v.parse::<u64>().map_err(|_| bad(format!("--chunk: {v:?} is not a number")))?;
                usize::try_from(n).map_err(|_| bad("chunk is too large".into()))?;
                chunk = Some(n);
            }
            args::Arg::Option("--verify") => {
                let v = p.take_value("--verify").map_err(bad)?;
                verify = v.parse::<u64>().map_err(|_| bad(format!("--verify: {v:?} is not a number")))?;
            }
            args::Arg::Option("--iq-planes") => {
                let v = p.take_value("--iq-planes").map_err(bad)?;
                iq_planes = Some(if v == "env" { IqPlanesSpec::Env } else { IqPlanesSpec::Preset(astral_core::settings::preset(v).map_err(|e| bad(e.to_string()))?) });
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let dir = dir.ok_or_else(|| bad("missing checkpoint directory".into()))?;
    Ok(ParsedQwen4Inspect { dir, caps, chunk, verify, iq_planes })
}

/// `qwen4-inspect <dir> [--capacity 8192,32768,...] [--chunk 1024] [--verify 16] [--iq-planes <preset|env>]`: spec, tensor
/// catalog and memory plans of a Qwen4 checkpoint directory, as JSON. Reads headers only.
pub(super) fn cmd_qwen4_inspect(a: &[String]) -> std::result::Result<bool, CliError> {
    Ok(run_qwen4_inspect(parse_qwen4_inspect_args(a)?)?)
}

fn run_qwen4_inspect(parsed: ParsedQwen4Inspect) -> Result<bool> {
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-inspect: {m}"));
    let mut chunk = parsed.chunk;
    let dir = std::path::Path::new(&parsed.dir);
    let planes = if let Some(spec) = parsed.iq_planes {
        if let IqPlanesSpec::Preset(preset) = spec {
            astral_core::settings::use_preset(preset)?;
            chunk.get_or_insert(preset.tmax as u64);
        }
        astral_core::settings::check()?;
        let tmax = usize::try_from(chunk.unwrap_or(1024)).map_err(|_| bad("chunk is too large".into()))?;
        Some(astral_model::qwen4::session::inspect_iq_planes(dir, tmax)?)
    } else {
        None
    };
    let mut out = astral_model::qwen4::inspect(dir, &parsed.caps, chunk.unwrap_or(1024), parsed.verify)?;
    if let Some(planes) = planes {
        out["iq_prefill"] = planes;
    }
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use astral_model::qwen4::loop_ref::{Ablation, SHatMode};
    use astral_model::qwen4::mtp_ref::HNorm;
    use astral_model::qwen4::ref_weights::MtpExperts;
    use astral_model::qwen4::session::{LoopFault, TxnFault};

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
    fn qwen4_inspect_parses_equals_space_double_dash_and_rejects_invalid() {
        let a = parse_qwen4_inspect_args(&strs(&["dir", "--capacity=1024,2048", "--chunk=4096", "--verify=8", "--iq-planes=env"])).unwrap();
        let b = parse_qwen4_inspect_args(&strs(&["--capacity", "1024,2048", "--chunk", "4096", "--verify", "8", "--iq-planes", "env", "dir"])).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.caps, vec![1024, 2048]);
        assert_eq!(a.chunk, Some(4096));
        assert_eq!(a.verify, 8);
        assert_eq!(a.iq_planes, Some(IqPlanesSpec::Env));

        let dashed = parse_qwen4_inspect_args(&strs(&["--iq-planes=qwen4-rtx4090", "--", "--ckpt"])).unwrap();
        assert_eq!(dashed.dir, "--ckpt");
        assert!(matches!(dashed.iq_planes, Some(IqPlanesSpec::Preset(p)) if p.name == "qwen4-rtx4090"));

        for (argv, needle) in [
            (vec![], "missing checkpoint directory"),
            (vec!["dir", "extra"], "unexpected argument extra"),
            (vec!["dir", "--bogus"], "unknown option --bogus"),
            (vec!["dir", "--chunk"], "needs a value"),
            (vec!["dir", "--chunk=abc"], "not a number"),
            (vec!["dir", "--capacity=1,bad"], "not a number"),
            (vec!["dir", "--verify=bad"], "not a number"),
            (vec!["dir", "--iq-planes=nope"], "no preset"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_inspect_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-inspect", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }

    #[test]
    fn qwen4_txn_parses_equals_space_double_dash_and_rejects_invalid() {
        let a = parse_qwen4_txn_args(&strs(&["dir", "out", "--capacity=4096", "--kmax=5", "--tail=4", "--arms=txn,overrun,hist", "--loop=ldir", "--passes=2", "--state-commit", "1", "2"])).unwrap();
        let b = parse_qwen4_txn_args(&strs(&[
            "--state-commit",
            "--capacity",
            "4096",
            "--kmax",
            "5",
            "--tail",
            "4",
            "--arms",
            "txn,overrun,hist",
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
        assert_eq!(a.kmax, 5);
        assert!(a.state_commit);
        assert_eq!(a.arms, vec![("txn".into(), TxnFault::None), ("overrun".into(), TxnFault::StateOverrun), ("hist".into(), TxnFault::SkipPleHistory)]);

        let dashed = parse_qwen4_txn_args(&strs(&["--kmax=3", "--", "-dir", "-out", "@ids.txt"])).unwrap();
        assert_eq!(dashed.dir, "-dir");
        assert_eq!(dashed.out, "-out");
        assert_eq!(dashed.id_args, vec!["@ids.txt"]);

        for (argv, needle) in [
            (vec!["dir", "out"], "requires at least 3 arguments"),
            (vec!["dir", "out", "--kmax=0", "1"], "kmax"),
            (vec!["dir", "out", "--kmax=16", "1"], "kmax"),
            (vec!["dir", "out", "--kmax", "1"], "requires at least 3 arguments"),
            (vec!["dir", "out", "--passes=2", "1"], "--passes needs --loop"),
            (vec!["dir", "out", "--loop=l", "--passes=0", "1"], "passes"),
            (vec!["dir", "out", "--arms=overrun", "1"], "--state-commit"),
            (vec!["dir", "out", "--state-commit=1", "1"], "does not take a value"),
            (vec!["dir", "out", "--bogus", "1"], "unknown option --bogus"),
            (vec!["dir", "out", "1", "--bogus"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_txn_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-txn", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }

    #[test]
    fn qwen4_mtp_and_mtp_ref_parse_and_reject_invalid() {
        let a = parse_qwen4_mtp_args(&strs(&["dir", "out", "--depth=4", "--hnorm=stream", "1", "2"])).unwrap();
        let b = parse_qwen4_mtp_args(&strs(&["--depth", "4", "--hnorm", "stream", "dir", "out", "1", "2"])).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.depth, 4);
        assert_eq!(a.hnorm, HNorm::PerStream);

        let dashed = parse_qwen4_mtp_args(&strs(&["--", "-dir", "-out", "1"])).unwrap();
        assert_eq!(dashed.dir, "-dir");

        for (argv, needle) in [
            (vec!["dir", "out"], "requires at least 3 arguments"),
            (vec!["dir", "out", "--depth=0", "1"], "depth"),
            (vec!["dir", "out", "--hnorm=bad", "1"], "hnorm"),
            (vec!["dir", "out", "--depth"], "needs a value"),
            (vec!["dir", "out", "--bogus", "1"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_mtp_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-mtp", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }

        let r1 = parse_qwen4_mtp_ref_args(&strs(&["dir", "gpu_out", "--experts=bf16"])).unwrap();
        let r2 = parse_qwen4_mtp_ref_args(&strs(&["--experts", "bf16", "dir", "gpu_out"])).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r1.experts, MtpExperts::Bf16);

        let r_dash = parse_qwen4_mtp_ref_args(&strs(&["--", "-dir", "-gpu_out"])).unwrap();
        assert_eq!(r_dash.experts, MtpExperts::Nvfp4);
        assert_eq!(r_dash.dir, "-dir");

        for (argv, needle) in [
            (vec!["dir"], "requires 2 arguments"),
            (vec!["dir", "gpu_out", "extra"], "unexpected argument extra"),
            (vec!["dir", "gpu_out", "--experts=fp8"], "experts"),
            (vec!["dir", "gpu_out", "--experts"], "needs a value"),
            (vec!["dir", "gpu_out", "--bogus"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_mtp_ref_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-mtp-ref", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }

    #[test]
    fn qwen4_gpu_parses_equals_space_double_dash_and_rejects_invalid() {
        let a = parse_qwen4_gpu_args(&strs(&[
            "dir",
            "out",
            "--capacity=4096",
            "--teacher=ref",
            "--generate=8",
            "--dump-layers=0,3",
            "--kept-only",
            "--tmax=256",
            "--score-bytes=1024",
            "--loop=ldir",
            "--passes=3",
            "--loop-fault=rem",
            "--router",
            "1",
            "2",
        ]))
        .unwrap();
        let b = parse_qwen4_gpu_args(&strs(&[
            "--capacity",
            "4096",
            "--teacher",
            "ref",
            "--generate",
            "8",
            "--dump-layers",
            "0,3",
            "--kept-only",
            "--tmax",
            "256",
            "--score-bytes",
            "1024",
            "--loop",
            "ldir",
            "--passes",
            "3",
            "--loop-fault",
            "rem",
            "--router",
            "dir",
            "out",
            "1",
            "2",
        ]))
        .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.dump, Some(vec![0, 3]));
        assert_eq!(a.loop_fault, Some(("rem".into(), LoopFault::Rem)));
        assert!(a.router && a.kept_only);

        let dashed = parse_qwen4_gpu_args(&strs(&["--router", "--", "-dir", "-out", "1"])).unwrap();
        assert_eq!(dashed.dir, "-dir");
        assert!(dashed.router);

        for (argv, needle) in [
            (vec!["dir", "out"], "requires at least 3 arguments"),
            (vec!["dir", "out", "--kept-only", "1"], "--kept-only needs --dump-layers"),
            (vec!["dir", "out", "--passes=2", "1"], "--passes and --loop-fault need --loop"),
            (vec!["dir", "out", "--loop-fault=rem", "1"], "--passes and --loop-fault need --loop"),
            (vec!["dir", "out", "--loop=l", "--loop-fault=bad", "1"], "loop fault"),
            (vec!["dir", "out", "--tmax=0", "1"], "tmax"),
            (vec!["dir", "out", "--tmax=8193", "1"], "tmax"),
            (vec!["dir", "out", "--router=1", "1"], "does not take a value"),
            (vec!["dir", "out", "--kept-only=1", "1"], "does not take a value"),
            (vec!["dir", "out", "--bogus", "1"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_gpu_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-gpu", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }

    #[test]
    fn qwen4_draft_ab_ref_and_loop_ref_parse_and_reject_invalid() {
        let dab_a = parse_qwen4_draft_ab_args(&strs(&["t", "d", "p", "o.json", "--first=4", "--step=2", "1", "2"])).unwrap();
        let dab_b = parse_qwen4_draft_ab_args(&strs(&["--first", "4", "--step", "2", "t", "d", "p", "o.json", "1", "2"])).unwrap();
        assert_eq!(dab_a, dab_b);
        assert_eq!((dab_a.first, dab_a.step), (4, 2));
        for (argv, needle) in [
            (vec!["t", "d", "p", "o.json", "--first=4"], "requires at least 5 arguments"),
            (vec!["t", "d", "p", "o.json", "1"], "--first"),
            (vec!["t", "d", "p", "o.json", "--first=4", "--step=0", "1"], "step"),
            (vec!["t", "d", "p", "o.json", "--first=4", "--bogus", "1"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_draft_ab_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-draft-ab", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }

        let ref_a = parse_qwen4_ref_args(&strs(&["dir", "out", "--no-ple", "--layer=3", "--input=in.f32", "1", "2"])).unwrap();
        let ref_b = parse_qwen4_ref_args(&strs(&["--no-ple", "--layer", "3", "--input", "in.f32", "dir", "out", "1", "2"])).unwrap();
        assert_eq!(ref_a, ref_b);
        assert!(ref_a.no_ple);
        assert_eq!(ref_a.layer, Some(3));
        for (argv, needle) in [
            (vec!["dir", "out"], "requires at least 3 arguments"),
            (vec!["dir", "out", "--layer=3", "1"], "--layer needs --input"),
            (vec!["dir", "out", "--input=f", "1"], "--input needs --layer"),
            (vec!["dir", "out", "--no-ple=true", "1"], "does not take a value"),
            (vec!["dir", "out", "--bogus", "1"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_ref_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-ref", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }

        let lr_a = parse_qwen4_loop_ref_args(&strs(&["dir", "ldir", "out", "--passes=2", "--anchor-only", "--s-hat=rms_match", "--router", "1"])).unwrap();
        let lr_b = parse_qwen4_loop_ref_args(&strs(&["--passes", "2", "--anchor-only", "--s-hat", "rms_match", "--router", "dir", "ldir", "out", "1"])).unwrap();
        assert_eq!(lr_a, lr_b);
        assert_eq!(lr_a.ablation, Ablation::AnchorOnly);
        assert_eq!(lr_a.s_hat, Some(SHatMode::RmsMatch));
        assert!(lr_a.router);
        for (argv, needle) in [
            (vec!["dir", "ldir", "out"], "requires at least 4 arguments"),
            (vec!["dir", "ldir", "out", "--passes=0", "1"], "passes"),
            (vec!["dir", "ldir", "out", "--s-hat=bad", "1"], "rms_match"),
            (vec!["dir", "ldir", "out", "--anchor-only=1", "1"], "does not take a value"),
            (vec!["dir", "ldir", "out", "--router=1", "1"], "does not take a value"),
            (vec!["dir", "ldir", "out", "--bogus", "1"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_qwen4_loop_ref_args(&strs(&argv)));
            assert_eq!(cmd, "qwen4-loop-ref", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }
}
