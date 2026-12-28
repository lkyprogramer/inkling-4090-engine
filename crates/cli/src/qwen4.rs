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
pub(super) fn cmd_qwen4_gpu(dir: &str, out: &str, args: &[String]) -> Result<bool> {
    use astral_model::qwen4::session::{Session, Weights};
    use serde_json::json;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-gpu: {m}"));
    let (mut capacity, mut teacher, mut generate, mut dump, mut i) = (8192u32, None::<String>, 0usize, None::<Vec<usize>>, 0usize);
    let mut score_bytes = astral_model::qwen4::memory::INDEXER_SCORE_BYTES;
    let mut dump_tmax = 128usize;
    let (mut loop_dir, mut passes) = (None::<String>, None::<u32>);
    let mut loop_fault = None::<(String, astral_model::qwen4::session::LoopFault)>;
    let (mut router, mut kept_only) = (false, false);
    while i < args.len() && args[i].starts_with("--") {
        if args[i] == "--router" {
            (router, i) = (true, i + 1);
            continue;
        }
        if args[i] == "--kept-only" {
            (kept_only, i) = (true, i + 1);
            continue;
        }
        let v = args.get(i + 1).ok_or_else(|| bad(format!("{} needs a value", args[i])))?;
        match args[i].as_str() {
            "--capacity" => capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?,
            "--loop-fault" => loop_fault = Some((v.clone(), astral_model::qwen4::session::LoopFault::parse(v).ok_or_else(|| bad(format!("loop fault {v}")))?)),
            "--teacher" => teacher = Some(v.clone()),
            "--generate" => generate = v.parse().map_err(|_| bad(format!("generate {v}")))?,
            "--score-bytes" => score_bytes = v.parse().map_err(|_| bad(format!("score bytes {v}")))?,
            "--tmax" => dump_tmax = v.parse().ok().filter(|t| (1..=8192).contains(t)).ok_or_else(|| bad(format!("tmax {v} (1..=8192)")))?,
            "--dump-layers" => dump = Some(v.split(',').map(|x| x.parse().map_err(|_| bad(format!("layer {x}")))).collect::<Result<_>>()?),
            "--loop" => loop_dir = Some(v.clone()),
            "--passes" => passes = Some(v.parse().map_err(|_| bad(format!("passes {v}")))?),
            o => return Err(bad(format!("unknown option {o}"))),
        }
        i += 2;
    }
    let toks = read_ids(&args[i..])?;
    if kept_only && dump.is_none() {
        return Err(bad("--kept-only needs --dump-layers".into()));
    }
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let mut marks = vec![("context", ctx.mem_info()?)];
    let t0 = std::time::Instant::now();
    let w = Weights::load(&ctx, std::path::Path::new(dir), |l| eprintln!("qwen4-gpu: layer {l} loaded ({:.0} s)", t0.elapsed().as_secs_f64()))?;
    let (load_s, weight_bytes) = (t0.elapsed().as_secs_f64(), w.bytes);
    marks.push(("weights", ctx.mem_info()?));
    // LQ-R01: the looped trunk of the checkpoint in --loop at --passes (default: its num_passes).
    let looped = match &loop_dir {
        None if passes.is_some() || loop_fault.is_some() => return Err(bad("--passes and --loop-fault need --loop".into())),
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
pub(super) fn cmd_qwen4_draft_ab(target: &str, draft_dir: &str, prefix: &str, out: &str, args: &[String]) -> Result<bool> {
    use astral_loader::safetensors_set::SafetensorsSet;
    use astral_model::qwen4::draft_ref::{accepted, Bf16Rows, Draft};
    use astral_model::qwen4::plan::TapStyle;
    use astral_model::qwen4::reference::TableRows;
    use astral_model::qwen4::weights::PREFIX;
    use serde_json::json;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-draft-ab: {m}"));
    let (mut first, mut step, mut i) = (None::<usize>, 1usize, 0usize);
    while i < args.len() && args[i].starts_with("--") {
        let v = args.get(i + 1).ok_or_else(|| bad(format!("{} needs a value", args[i])))?;
        match args[i].as_str() {
            "--first" => first = Some(v.parse().map_err(|_| bad(format!("first {v}")))?),
            "--step" => step = v.parse().ok().filter(|&s: &usize| s > 0).ok_or_else(|| bad(format!("step {v}")))?,
            o => return Err(bad(format!("unknown option {o}"))),
        }
        i += 2;
    }
    let first = first.ok_or_else(|| bad("--first (the first generated position) is required".into()))?;
    let toks = read_ids(&args[i..])?;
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
pub(super) fn cmd_qwen4_ref(dir: &str, out: &str, ids: &[String]) -> Result<bool> {
    use serde_json::json;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-ref: {m}"));
    let (mut no_ple, mut layer, mut input, mut i) = (false, None::<usize>, None::<String>, 0usize);
    while i < ids.len() && ids[i].starts_with("--") {
        match ids[i].as_str() {
            "--no-ple" => no_ple = true,
            o @ ("--layer" | "--input") => {
                let v = ids.get(i + 1).ok_or_else(|| bad(format!("{o} needs a value")))?;
                if o == "--layer" {
                    layer = Some(v.parse().map_err(|_| bad(format!("layer {v}")))?);
                } else {
                    input = Some(v.clone());
                }
                i += 1;
            }
            o => return Err(bad(format!("unknown option {o}"))),
        }
        i += 1;
    }
    let toks: Vec<i64> = read_ids(&ids[i..])?.into_iter().map(i64::from).collect();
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
pub(super) fn cmd_qwen4_loop_ref(dir: &str, loop_dir: &str, out: &str, args: &[String]) -> Result<bool> {
    use astral_model::qwen4::loop_ref::{Ablation, LoopRef, SHatMode};
    use serde_json::json;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-loop-ref: {m}"));
    let (mut passes, mut ablation, mut s_hat, mut i) = (None::<u32>, Ablation::None, None::<SHatMode>, 0usize);
    let mut router = false;
    while i < args.len() && args[i].starts_with("--") {
        match args[i].as_str() {
            "--anchor-only" => ablation = Ablation::AnchorOnly,
            "--router" => router = true,
            o @ ("--passes" | "--s-hat") => {
                let v = args.get(i + 1).ok_or_else(|| bad(format!("{o} needs a value")))?;
                if o == "--passes" {
                    passes = Some(v.parse().map_err(|_| bad(format!("passes {v}")))?);
                } else {
                    s_hat = Some(SHatMode::parse(v).map_err(bad)?);
                }
                i += 1;
            }
            o => return Err(bad(format!("unknown option {o}"))),
        }
        i += 1;
    }
    let toks: Vec<i64> = read_ids(&args[i..])?.into_iter().map(i64::from).collect();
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
pub(super) fn cmd_qwen4_txn(dir: &str, out: &str, args: &[String]) -> Result<bool> {
    use astral_model::qwen4::session::{CommitMode, LoopWeights, Session, TxnFault, Weights};
    use serde_json::json;
    use std::io::Write;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-txn: {m}"));
    let (mut capacity, mut kmax, mut tail, mut arms, mut i) = (0u32, 7usize, 8usize, "txn,gdn,ple,replay".to_string(), 0usize);
    let (mut loop_dir, mut passes) = (None::<String>, None::<u32>);
    let mut state_commit = false;
    while i < args.len() && args[i].starts_with("--") {
        if args[i] == "--state-commit" {
            (state_commit, i) = (true, i + 1);
            continue;
        }
        let v = args.get(i + 1).ok_or_else(|| bad(format!("{} needs a value", args[i])))?;
        match args[i].as_str() {
            "--capacity" => capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?,
            "--loop" => loop_dir = Some(v.clone()),
            "--passes" => passes = Some(v.parse().map_err(|_| bad(format!("passes {v}")))?),
            "--kmax" => kmax = v.parse().ok().filter(|k| (1..=15).contains(k)).ok_or_else(|| bad(format!("kmax {v} (1..=15)")))?,
            "--tail" => tail = v.parse().map_err(|_| bad(format!("tail {v}")))?,
            "--arms" => arms = v.clone(),
            o => return Err(bad(format!("unknown option {o}"))),
        }
        i += 2;
    }
    let arms: Vec<(String, TxnFault)> = arms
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
        .collect::<Result<_>>()?;
    let prompt = read_ids(&args[i..])?;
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
        None if passes.is_some() => return Err(bad("--passes needs --loop".into())),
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
pub(super) fn cmd_qwen4_mtp(dir: &str, out: &str, args: &[String]) -> Result<bool> {
    use astral_model::qwen4::mtp_ref::HNorm;
    use astral_model::qwen4::session::{Session, Weights};
    use serde_json::json;
    use std::time::Instant;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-mtp: {m}"));
    let (mut depth, mut hnorm, mut i) = (3usize, HNorm::Global, 0usize);
    while i < args.len() && args[i].starts_with("--") {
        let v = args.get(i + 1).ok_or_else(|| bad(format!("{} needs a value", args[i])))?;
        match args[i].as_str() {
            "--depth" => depth = v.parse().ok().filter(|&x: &usize| x > 0).ok_or_else(|| bad(format!("depth {v}")))?,
            "--hnorm" => hnorm = HNorm::parse(v).ok_or_else(|| bad(format!("hnorm {v} (global or stream)")))?,
            o => return Err(bad(format!("unknown option {o}"))),
        }
        i += 2;
    }
    let ids = read_ids(&args[i..])?;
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
pub(super) fn cmd_qwen4_mtp_ref(dir: &str, gpu_out: &str, args: &[String]) -> Result<bool> {
    use astral_model::qwen4::mtp_ref::HNorm;
    use astral_model::qwen4::ref_weights::{Checkpoint, MtpExperts};
    use serde_json::{json, Value};
    use std::time::Instant;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-mtp-ref: {m}"));
    let experts = match args {
        [] => MtpExperts::Nvfp4,
        [o, v] if o == "--experts" && v == "nvfp4" => MtpExperts::Nvfp4,
        [o, v] if o == "--experts" && v == "bf16" => MtpExperts::Bf16,
        _ => return Err(bad(format!("options {args:?} (--experts nvfp4|bf16)"))),
    };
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

/// `qwen4-inspect <dir> [--capacity 8192,32768,...] [--chunk 1024] [--verify 16]`: spec, tensor
/// catalog and memory plans of a Qwen4 checkpoint directory, as JSON. Reads headers only.
pub(super) fn cmd_qwen4_inspect(dir: &str, opts: &[String]) -> Result<bool> {
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-inspect: {m}"));
    let (mut caps, mut chunk, mut verify) = (vec![8192u64, 32_768, 131_072, 204_800], None, 16u64);
    let mut iq_planes = None;
    let mut it = opts.iter();
    while let Some(o) = it.next() {
        let v = it.next().ok_or_else(|| bad(format!("{o} needs a value")))?;
        let num = |s: &str| s.parse::<u64>().map_err(|_| bad(format!("{o}: {s:?} is not a number")));
        match o.as_str() {
            "--capacity" => caps = v.split(',').map(num).collect::<Result<_>>()?,
            "--chunk" => chunk = Some(num(v)?),
            "--verify" => verify = num(v)?,
            "--iq-planes" => iq_planes = Some(v.as_str()),
            _ => return Err(bad(format!("unknown option {o}"))),
        }
    }
    let dir = std::path::Path::new(dir);
    let planes = if let Some(which) = iq_planes {
        if which != "env" {
            let preset = astral_core::settings::preset(which)?;
            astral_core::settings::use_preset(preset)?;
            chunk.get_or_insert(preset.tmax as u64);
        }
        astral_core::settings::check()?;
        let tmax = usize::try_from(chunk.unwrap_or(1024)).map_err(|_| bad("chunk is too large".into()))?;
        Some(astral_model::qwen4::session::inspect_iq_planes(dir, tmax)?)
    } else {
        None
    };
    let mut out = astral_model::qwen4::inspect(dir, &caps, chunk.unwrap_or(1024), verify)?;
    if let Some(planes) = planes {
        out["iq_prefill"] = planes;
    }
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    Ok(true)
}
