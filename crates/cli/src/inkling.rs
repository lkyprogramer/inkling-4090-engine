// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Inkling 2 Mini: checks, scores, dumps and generation.

use super::*;

/// The prompt of the llama.cpp eval-callback dump (identified by `verify-embd`).
pub(super) const GOLDEN_PROMPT: [u32; 5] = [371, 151451, 149879, 151194, 149884];

pub(super) fn load_session(path: &str, capacity: u32) -> Result<astral_model::inkling::Session> {
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let g = astral_loader::open_model(path)?;
    let t0 = std::time::Instant::now();
    let w = astral_model::inkling::Weights::load(&ctx, &g)?;
    eprintln!("loaded {:.2} GB of weights in {:.1} s", w.bytes as f64 / 1e9, t0.elapsed().as_secs_f64());
    let mut s = astral_model::inkling::Session::new(&ctx, w, capacity)?;
    // ASTRAL_SAMPLE=temperature,top_p,seed: sample instead of greedy decoding.
    if let Ok(v) = astral_core::settings::var("ASTRAL_SAMPLE") {
        let bad = || astral_core::AstralError::Invalid("ASTRAL_SAMPLE must be temperature,top_p,seed".into());
        let f: Vec<&str> = v.split(',').collect();
        let [t, p, seed] = f[..] else { return Err(bad()) };
        s.set_sampling(Some((t.parse().map_err(|_| bad())?, p.parse().map_err(|_| bad())?, seed.parse().map_err(|_| bad())?)))?;
    }
    Ok(s)
}

/// Max |a - b| over the printed edges of every row, after checking full captured geometry.
pub(super) fn row_diff<'a>(rows: impl ExactSizeIterator<Item = &'a [f32]>, printed: &astral_testing::golden::PrintedTensor, width: usize) -> Result<f64> {
    let invalid = |message: String| astral_core::AstralError::Invalid(format!("{}: {message}", printed.name));
    if rows.len() == 0 || rows.len() != printed.rows.len() || width < 6 || !printed.sum.is_finite() {
        return Err(invalid(format!("incompatible rows or non-finite sum (Astral {}, callback {}, width {width})", rows.len(), printed.rows.len())));
    }
    let mut m = 0.0f64;
    for (i, (r, (head, tail))) in rows.zip(&printed.rows).enumerate() {
        if r.len() != width || r.iter().any(|v| !v.is_finite()) || head.iter().chain(tail).any(|v| !v.is_finite()) {
            return Err(invalid(format!("row {i} must have {width} finite values (Astral width {})", r.len())));
        }
        for j in 0..3 {
            m = m.max((r[j] as f64 - head[j]).abs()).max((r[width - 3 + j] as f64 - tail[j]).abs());
        }
    }
    Ok(m)
}

pub(super) fn ordered_layer_rows(captured: Vec<(usize, Vec<f32>)>, n_slots: usize, n_values: usize) -> Result<Vec<Vec<f32>>> {
    let mut ordered = vec![None; n_slots];
    for (slot, v) in captured {
        let layer = ordered.get_mut(slot).ok_or_else(|| astral_core::AstralError::Invalid(format!("unexpected captured layer slot {slot}")))?;
        if layer.is_some() || v.len() != n_values {
            return Err(astral_core::AstralError::Invalid(format!("layer slot {slot}: duplicate capture or length mismatch ({} values, expected {n_values})", v.len())));
        }
        *layer = Some(v);
    }
    ordered.into_iter().enumerate().map(|(slot, row)| row.ok_or_else(|| astral_core::AstralError::Invalid(format!("missing capture for layer slot {slot}")))).collect()
}

pub(super) fn cmd_verify_model(path: &str, log_path: &str) -> Result<bool> {
    let log = std::fs::read_to_string(log_path)?;
    let mut s = load_session(path, 64)?;
    let d = s.w.cfg.dim;
    let vocab = s.w.cfg.vocab;
    let n_slots = s.w.cfg.n_slots();
    let expected: Vec<_> = (0..n_slots).map(|slot| (format!("l_out-{slot}"), [d, GOLDEN_PROMPT.len(), 1, 1])).chain(std::iter::once(("result_output".into(), [vocab, 1, 1, 1]))).collect();
    let reference = astral_testing::golden::require_tensors(&log, &expected)?;
    let (output, layers) = reference.split_last().expect("expected includes result_output");
    s.capture = true;
    s.set_debug(true);
    let mut dbg: std::collections::BTreeMap<&'static str, Vec<Vec<f32>>> = Default::default();
    let mut order: Vec<&'static str> = Vec::new();
    let mut per_slot = vec![Vec::new(); n_slots];
    let mut next = 0;
    for &t in &GOLDEN_PROMPT {
        next = s.step(t)?;
        for (rows, row) in per_slot.iter_mut().zip(ordered_layer_rows(std::mem::take(&mut s.captured), n_slots, d)?) {
            rows.extend(row);
        }
        for (name, v) in s.take_debug() {
            if !order.contains(&name) {
                order.push(name);
            }
            dbg.entry(name).or_default().push(v);
        }
    }
    for name in &order {
        let rows = &dbg[name];
        let ours: f64 = rows.iter().flatten().map(|&x| x as f64).sum();
        match astral_testing::golden::parse_first(&log, &format!("{name}-{}", astral_model::inkling::tap_layer())) {
            Some(p) => match row_diff(rows.iter().map(Vec::as_slice), &p, rows[0].len()) {
                Ok(diff) => println!("  {name:<16} max|d| {diff:.2e}  sum astral {ours:>12.4} llama.cpp {:>12.4}", p.sum),
                Err(_) => println!("  {name:<16} sum astral {ours:>12.4} llama.cpp {:>12.4} (printed as {} rows)", p.sum, p.rows.len()),
            },
            None => println!("  {name:<16} sum astral {ours:>12.4}  first {:?}", &rows[0][..rows[0].len().min(3)]),
        }
    }
    let mut ok = true;
    for (slot, (rows, p)) in per_slot.iter().zip(layers).enumerate() {
        let sum: f64 = rows.iter().map(|&x| x as f64).sum();
        let diff = row_diff(rows.chunks_exact(d), p, d)?;
        let rel = (sum - p.sum).abs() / p.sum.abs().max(1.0);
        let pass = diff <= 0.05 * rows.iter().fold(1.0f32, |m, &x| m.max(x.abs())) as f64;
        ok &= pass;
        println!("l_out-{slot:<2}  max|d| {diff:.2e}  sum astral {sum:>12.4} llama.cpp {:>12.4} (rel {rel:.1e})  {}", p.sum, if pass { "ok" } else { "DIFF" });
    }
    let logits = s.logits()?;
    let sum: f64 = logits.iter().map(|&x| x as f64).sum();
    let diff = row_diff(std::iter::once(logits.as_slice()), output, vocab)?;
    println!("decode  result_output  max|d| {diff:.2e}  sum astral {sum:.4} llama.cpp {:.4}", output.sum);

    // The same prompt as one batched prefill (llama.cpp's dump is itself a prefill).
    s.reset()?;
    s.set_debug(false);
    let next_p = s.prefill(&GOLDEN_PROMPT)?;
    println!("prefill:");
    let captured = ordered_layer_rows(std::mem::take(&mut s.captured), n_slots, GOLDEN_PROMPT.len() * d)?;
    for (slot, (rows, p)) in captured.iter().zip(layers).enumerate() {
        let sum: f64 = rows.iter().map(|&x| x as f64).sum();
        let diff = row_diff(rows.chunks_exact(d), p, d)?;
        let pass = diff <= 0.05 * rows.iter().fold(1.0f32, |m, &x| m.max(x.abs())) as f64;
        ok &= pass;
        println!("l_out-{slot:<2}  max|d| {diff:.2e}  sum astral {sum:>12.4} llama.cpp {:>12.4}  {}", p.sum, if pass { "ok" } else { "DIFF" });
    }
    println!("prefill greedy next token: {next_p} (decode path: {next})");
    ok &= next_p == next;
    let logits = s.logits()?;
    let sum: f64 = logits.iter().map(|&x| x as f64).sum();
    let diff = row_diff(std::iter::once(logits.as_slice()), output, vocab)?;
    println!("result_output  max|d| {diff:.2e}  sum astral {sum:.4} llama.cpp {:.4}", output.sum);
    ok &= diff < 0.25;
    println!("greedy next token after the prompt: {next}");
    println!("verify-model coverage: slots {n_slots}, rows per layer {}, layer width {d}, terminal rows 1, vocab {vocab}", GOLDEN_PROMPT.len());
    println!("{}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

#[cfg(test)]
#[test]
pub(super) fn verify_model_rejects_incomplete_or_nonfinite_captured_rows() {
    let printed = astral_testing::golden::PrintedTensor { name: "test".into(), rows: vec![([0.0; 3], [0.0; 3]); 2], sum: 0.0 };
    let row = [0.0; 7];
    assert_eq!(row_diff([row.as_slice(), row.as_slice()].into_iter(), &printed, 7).unwrap(), 0.0);
    assert!(row_diff(std::iter::once(row.as_slice()), &printed, 7).is_err());
    assert!(row_diff([&row[..6], row.as_slice()].into_iter(), &printed, 7).is_err());
    assert!(row_diff([row.as_slice(); 3].into_iter(), &printed, 7).is_err());
    let mut interior_nan = row;
    interior_nan[3] = f32::NAN;
    assert!(row_diff([interior_nan.as_slice(), row.as_slice()].into_iter(), &printed, 7).is_err());
    let mut reference = printed.clone();
    reference.rows[0].0[0] = f64::INFINITY;
    assert!(row_diff([row.as_slice(); 2].into_iter(), &reference, 7).is_err());
}

#[cfg(test)]
#[test]
pub(super) fn verify_model_rejects_missing_duplicate_or_short_slot_captures() {
    assert_eq!(ordered_layer_rows(vec![(1, vec![2.0]), (0, vec![1.0])], 2, 1).unwrap(), vec![vec![1.0], vec![2.0]]);
    assert!(ordered_layer_rows(vec![(0, vec![1.0])], 2, 1).is_err());
    assert!(ordered_layer_rows(vec![(0, vec![1.0]), (0, vec![2.0])], 2, 1).is_err());
    assert!(ordered_layer_rows(vec![(0, vec![1.0]), (2, vec![2.0])], 2, 1).is_err());
    assert!(ordered_layer_rows(vec![(0, vec![]), (1, vec![2.0])], 2, 1).is_err());
}

/// Teacher-forced: after each token, our greedy pick and the top-2 logit margin.
pub(super) fn cmd_score(path: &str, ids: &[String]) -> Result<bool> {
    let toks = read_ids(ids)?;
    let mut s = load_session(path, (toks.len() + 1) as u32)?;
    let mut agree = 0;
    for (i, &t) in toks.iter().enumerate() {
        let next = s.step(t)?;
        let l = s.logits()?;
        if l.iter().any(|x| !x.is_finite()) {
            return Err(astral_core::AstralError::Invalid(format!("score: non-finite logits at position {i}")));
        }
        let mut best = (f32::MIN, 0usize, f32::MIN);
        for (j, &v) in l.iter().enumerate() {
            if v > best.0 {
                best = (v, j, best.0);
            } else if v > best.2 {
                best.2 = v;
            }
        }
        if let Some(&want) = toks.get(i + 1) {
            let ok = next == want;
            agree += ok as usize;
            println!("pos {i:>3}  next {next:>6}  want {want:>6}  {}  margin {:.3}  logit[want] {:.3}", if ok { "  " } else { "XX" }, best.0 - best.2, l[want as usize]);
        }
    }
    println!("agreement {agree}/{}", toks.len() - 1);
    Ok(true)
}

/// `dump-logits <model> <base> <out>`: token-by-token log-probs in the format of llama.cpp's
/// `llama-perplexity --kl-divergence-base` file, on the chunks and tokens read from `<base>`
/// (one written by llama.cpp), so the two engines can be compared position by position.
/// Mirrors b12751 `tools/perplexity/perplexity.cpp`: header `_logits_`, n_ctx, n_vocab,
/// n_chunk, tokens; then per chunk the second half (positions n_ctx/2 .. n_ctx-2), each
/// as [scale f32, min_log_prob f32, n_vocab x u16] padded to an even count. No BOS is added
/// (Inkling's GGUF has add_bos false). With ASTRAL_DUMP_PREFILL=1 each chunk's first half is
/// prefilled in one batch and only the scored positions are decode steps.
pub(super) fn cmd_dump_logits(path: &str, base: &str, out: &str) -> Result<bool> {
    use std::io::{Read, Write};
    let bad = |m: String| astral_core::AstralError::Invalid(m);
    let mut f = std::io::BufReader::new(std::fs::File::open(base).map_err(|e| bad(format!("{base}: {e}")))?);
    let mut magic = [0u8; 8];
    let mut i32s = [0u8; 12];
    f.read_exact(&mut magic).and_then(|_| f.read_exact(&mut i32s)).map_err(|e| bad(format!("{base}: {e}")))?;
    if &magic != b"_logits_" {
        return Err(bad(format!("{base}: not a llama.cpp logits file")));
    }
    let rd = |i: usize| i32::from_le_bytes(i32s[4 * i..4 * i + 4].try_into().unwrap());
    let (n_ctx, n_vocab, n_chunk) = (rd(0), rd(1), rd(2));
    if n_ctx < 4 || n_vocab < 2 || n_chunk < 1 {
        return Err(bad(format!("{base}: bad header n_ctx {n_ctx} n_vocab {n_vocab} n_chunk {n_chunk}")));
    }
    let (n_ctx, n_vocab, n_chunk) = (n_ctx as usize, n_vocab as usize, n_chunk as usize);
    let mut tb = vec![0u8; n_ctx * n_chunk * 4];
    f.read_exact(&mut tb).map_err(|e| bad(format!("{base}: tokens: {e}")))?;
    let tokens: Vec<u32> = tb.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let mut s = load_session(path, n_ctx as u32 + 1)?;
    // ASTRAL_DUMP_FIRST=k scores positions k..n_ctx-2 instead of the second half (dense
    // long-document diagnosis, T25); the record count then tells readers the first position.
    let first = match astral_core::settings::var("ASTRAL_DUMP_FIRST") {
        Ok(v) => v.parse::<usize>().ok().filter(|&k| k >= 1 && k < n_ctx - 1).ok_or_else(|| bad(format!("ASTRAL_DUMP_FIRST={v}: need 1..{}", n_ctx - 1)))?,
        Err(_) => n_ctx / 2,
    };
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let mut w = std::io::BufWriter::new(std::fs::File::create(out).map_err(|e| bad(format!("{out}: {e}")))?);
    let io = |e: std::io::Error| bad(format!("{out}: {e}"));
    w.write_all(&magic).and_then(|_| w.write_all(&i32s)).and_then(|_| w.write_all(&tb)).map_err(io)?;
    let mut rec = vec![0u16; nv];
    let t0 = std::time::Instant::now();
    // ASTRAL_DUMP_PREFILL=1: the serving path, a batched prefill up to the first scored position,
    // then decode steps.
    let prefill = astral_core::settings::var_os("ASTRAL_DUMP_PREFILL").is_some();
    for c in 0..n_chunk {
        s.reset()?;
        let toks = &tokens[c * n_ctx..(c + 1) * n_ctx];
        if prefill {
            s.prefill(&toks[..first])?;
        }
        for (j, &t) in toks[..n_ctx - 1].iter().enumerate().skip(if prefill { first } else { 0 }) {
            s.step(t)?;
            if j < first {
                continue;
            }
            let l = s.logits()?;
            if l.len() != n_vocab {
                return Err(bad(format!("vocab mismatch: astral {} vs file {n_vocab}", l.len())));
            }
            encode_log_probs(&l, &mut rec);
            let bytes: Vec<u8> = rec.iter().flat_map(|v| v.to_le_bytes()).collect();
            w.write_all(&bytes).map_err(io)?;
        }
        eprintln!("chunk {}/{n_chunk} done ({:.1} s)", c + 1, t0.elapsed().as_secs_f64());
    }
    w.flush().map_err(io)?;
    Ok(true)
}

/// llama.cpp's `log_softmax` encoder (perplexity.cpp): log-probs within 16 of the max, as
/// u16 steps of (max - min) / 65535 above `min_log_prob`; slots 0..4 hold scale and min.
pub(super) fn encode_log_probs(logits: &[f32], rec: &mut [u16]) {
    let mut max = logits[0];
    let mut min = logits[0];
    for &v in &logits[1..] {
        max = max.max(v);
        min = min.min(v);
    }
    min = min.max(max - 16.0);
    let sum: f64 = logits.iter().map(|&v| (v - max).exp() as f64).sum();
    let lse = sum.ln() as f32;
    let min_log_prob = min - max - lse;
    let scale = (max - min) / 65535.0;
    rec.fill(0);
    let (sb, mb) = (scale.to_bits(), min_log_prob.to_bits());
    rec[..4].copy_from_slice(&[sb as u16, (sb >> 16) as u16, mb as u16, (mb >> 16) as u16]);
    if scale != 0.0 {
        let inv = 1.0 / scale;
        for (r, &v) in rec[4..].iter_mut().zip(logits) {
            *r = if v > min { (inv * (v - min)).round_ties_even() as u16 } else { 0 };
        }
    }
}

/// `xm-score <model> <jobs.jsonl> <out.jsonl>`: XM-01, the Astral scorer of the XM base (CodexGame
/// lab package `tools/xm`, contract XM-00). The runner tokenizes each plan item and writes one job per
/// line: `item`, `kind` (`e1s`, `e1l` or `e3`), `ids`, `prompt_bytes`, and for E1 `first` (the first
/// scored token) and `scored_bytes`, for E3 `decode_tokens`; `row` holds the fields passed through to
/// the output line. E1 prefills `ids[..first]` and scores every later token with decode steps: exact
/// nll from the logits (log-sum-exp in f64). E3 times a prefill of all ids and `decode_tokens` greedy
/// steps, EOS ignored. Each output line is the job's `row` plus an `astral.run_receipt.v1` `receipt`
/// (`astral-obs`) whose identity is read from XM_ENGINE_COMMIT, XM_BINARY_SHA256, XM_MODEL_ID,
/// XM_ASSET_SHA256, XM_PROFILE and XM_TOKENIZER_SHA256; nothing is scored when that identity is
/// incomplete. Nothing else in the engine changes.
pub(super) fn cmd_xm_score(path: &str, jobs_path: &str, out: &str) -> Result<bool> {
    use serde_json::{json, Value};
    use std::io::Write;
    let bad = |m: String| astral_core::AstralError::Invalid(m);
    if astral_core::settings::var_os("ASTRAL_SAMPLE").is_some() {
        return Err(bad("xm-score decodes greedily: unset ASTRAL_SAMPLE".into()));
    }
    let var = |k: &str| std::env::var(k).unwrap_or_default();
    let identity = astral_obs::Identity {
        engine_commit: var("XM_ENGINE_COMMIT"),
        binary_sha256: var("XM_BINARY_SHA256"),
        model_id: var("XM_MODEL_ID"),
        asset_manifest_sha256: var("XM_ASSET_SHA256"),
        numerics_profile: var("XM_PROFILE"),
        tokenizer_sha256: var("XM_TOKENIZER_SHA256"),
        template_sha256: None,
        sampling: "greedy".into(),
        effort: None,
    };
    let probe = astral_obs::RunReceipt { identity: identity.clone(), workload: astral_obs::Workload { suite: "xm".into(), case_id: "identity".into(), ..Default::default() }, ..Default::default() };
    if !probe.problems().is_empty() {
        return Err(bad(format!("xm-score: incomplete identity: {}", probe.problems().join("; "))));
    }
    struct Job {
        item: String,
        e3: bool,
        ids: Vec<u32>,
        first: usize,
        decode: usize,
        prompt_bytes: u64,
        scored_bytes: u64,
        row: serde_json::Map<String, Value>,
    }
    let text = std::fs::read_to_string(jobs_path)?;
    let mut jobs = Vec::new();
    for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let at = |m: &str| bad(format!("{jobs_path}:{}: {m}", n + 1));
        let v: Value = serde_json::from_str(line).map_err(|e| at(&e.to_string()))?;
        let num = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| at(&format!("{k}: expected an unsigned integer")));
        let item = v.get("item").and_then(Value::as_str).ok_or_else(|| at("item"))?.to_string();
        let kind = v.get("kind").and_then(Value::as_str).ok_or_else(|| at("kind"))?;
        let ids = v
            .get("ids")
            .and_then(Value::as_array)
            .ok_or_else(|| at("ids"))?
            .iter()
            .map(|x| x.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| at("ids: expected token ids")))
            .collect::<Result<Vec<u32>>>()?;
        let row = v.get("row").and_then(Value::as_object).ok_or_else(|| at("row"))?.clone();
        let (e3, first, decode, scored_bytes) = match kind {
            "e3" => (true, 0, num("decode_tokens")? as usize, 0),
            "e1s" | "e1l" => (false, num("first")? as usize, 0, num("scored_bytes")?),
            other => return Err(at(&format!("kind {other:?}"))),
        };
        if ids.is_empty() || (!e3 && !(1..ids.len()).contains(&first)) || (e3 && decode == 0) {
            return Err(at("needs ids, 1 <= first < len(ids) for E1, decode_tokens >= 1 for E3"));
        }
        jobs.push(Job { item, e3, ids, first, decode, prompt_bytes: num("prompt_bytes")?, scored_bytes, row });
    }
    if jobs.is_empty() {
        return Err(bad(format!("{jobs_path}: no jobs")));
    }
    let cap = jobs.iter().map(|j| j.ids.len() + j.decode + 1).max().unwrap_or(1);
    let cap = u32::try_from(cap).map_err(|_| bad(format!("capacity {cap}")))?;
    // ASTRAL_Q4_PROFILE (XM profile `qwen4/astral/*`) selects the Qwen4 session; otherwise Inkling.
    let mut s: Box<dyn XmScorer> = match astral_core::settings::var("ASTRAL_Q4_PROFILE") {
        Ok(p) => Box::new(Q4Xm::load(path, cap, &p)?),
        Err(_) => Box::new(load_session(path, cap)?),
    };
    let mut w = std::io::BufWriter::new(std::fs::File::create(out).map_err(|e| bad(format!("{out}: {e}")))?);
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let t_all = std::time::Instant::now();
    for (n, j) in jobs.iter().enumerate() {
        s.reset()?;
        let suite = if j.e3 { "xm-e3" } else { "xm-e1" };
        let mut r = astral_obs::RunReceipt {
            identity: identity.clone(),
            workload: astral_obs::Workload { suite: suite.into(), case_id: j.item.clone(), prompt_bytes: j.prompt_bytes, prompt_tokens: j.ids.len() as u64, output_tokens: 0 },
            ..Default::default()
        };
        let mut row = j.row.clone();
        if j.e3 {
            let t0 = std::time::Instant::now();
            let mut next = s.prefill_next(&j.ids)?;
            let tp = ms(t0);
            let mut ids = vec![next];
            let t1 = std::time::Instant::now();
            for _ in 1..j.decode {
                next = s.step_next(next)?;
                ids.push(next);
            }
            r.phases = vec![("prefill".into(), tp), ("ttft".into(), tp), ("decode".into(), ms(t1))];
            r.workload.output_tokens = j.decode as u64;
            row.insert("output_ids".into(), json!(ids));
        } else {
            // The logits after ids[..k] predict ids[k] (see XmScorer::score).
            let t0 = std::time::Instant::now();
            let (scores, tp) = s.score(&j.ids, j.first)?;
            let total = ms(t0);
            let mut nll = Vec::with_capacity(scores.len());
            for (k, v) in (j.first..).zip(scores) {
                nll.push(v.ok_or_else(|| bad(format!("{}: token {k} (id {}): non-finite logits or id outside the vocabulary", j.item, j.ids[k])))?);
            }
            r.phases = vec![("prefill".into(), tp), ("score".into(), total - tp)];
            r.quality = Some(astral_obs::Quality { nll_nats: nll.iter().sum(), scored_tokens: nll.len() as u64, scored_bytes: j.scored_bytes });
            row.insert("token_nll".into(), json!(nll));
        }
        let p = r.problems();
        if !p.is_empty() {
            return Err(bad(format!("{}: receipt rejected: {}", j.item, p.join("; "))));
        }
        row.insert("receipt".into(), r.to_json());
        writeln!(w, "{}", Value::Object(row)).map_err(|e| bad(format!("{out}: {e}")))?;
        eprintln!("xm-score {}/{} {} ({:.0} s)", n + 1, jobs.len(), j.item, t_all.elapsed().as_secs_f64());
    }
    w.flush().map_err(|e| bad(format!("{out}: {e}")))?;
    Ok(true)
}

/// What `xm-score` needs from a model session.
pub(super) trait XmScorer {
    fn reset(&mut self) -> Result<()>;
    /// Prefill `ids` from a reset state; the greedy next token.
    fn prefill_next(&mut self, ids: &[u32]) -> Result<u32>;
    /// One token; the greedy next token.
    fn step_next(&mut self, id: u32) -> Result<u32>;
    /// From a reset state, the nll of `ids[k]` for every `k` in `first..ids.len()` (None: non-finite
    /// logits or an id outside the vocabulary), and the milliseconds until the first one's logits.
    fn score(&mut self, ids: &[u32], first: usize) -> Result<(Vec<Option<f64>>, f64)>;
}

/// Inkling: prefill up to the first scored token, then one decode step per scored token after it.
impl XmScorer for astral_model::inkling::Session {
    fn reset(&mut self) -> Result<()> {
        astral_model::inkling::Session::reset(self)
    }
    fn prefill_next(&mut self, ids: &[u32]) -> Result<u32> {
        self.prefill(ids)
    }
    fn step_next(&mut self, id: u32) -> Result<u32> {
        self.step(id)
    }
    fn score(&mut self, ids: &[u32], first: usize) -> Result<(Vec<Option<f64>>, f64)> {
        let t0 = std::time::Instant::now();
        self.prefill(&ids[..first])?;
        let tp = t0.elapsed().as_secs_f64() * 1e3;
        let mut nll = Vec::with_capacity(ids.len() - first);
        for k in first..ids.len() {
            if k > first {
                self.step(ids[k - 1])?;
            }
            nll.push(token_nll(&self.logits()?, ids[k]));
        }
        Ok((nll, tp))
    }
}

/// Qwen4 (`qwen4/astral/P0`): the Q4-08 session, numerics profile P0. E1 scores in launches of
/// `ASTRAL_Q4_TMAX` tokens (default 128) with every scored position's logits from the same launch,
/// not one decode step per token: the same kernels as prefill (decode-path agreement is the
/// one-token-per-launch check of `qwen4-gpu`).
pub(super) struct Q4Xm(pub(super) astral_model::qwen4::session::Session);

impl Q4Xm {
    pub(super) fn load(path: &str, capacity: u32, profile: &str) -> Result<Self> {
        use astral_model::qwen4::session::{Session, Weights};
        if profile != "P0" {
            return Err(astral_core::AstralError::Invalid(format!("xm-score: ASTRAL_Q4_PROFILE {profile:?}: only P0 exists")));
        }
        let tmax = match astral_core::settings::var("ASTRAL_Q4_TMAX") {
            Ok(v) => v.parse::<usize>().ok().filter(|&t| (1..=8192).contains(&t)).ok_or_else(|| astral_core::AstralError::Invalid(format!("ASTRAL_Q4_TMAX {v}")))?,
            Err(_) => 128,
        };
        let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
        let t0 = std::time::Instant::now();
        let w = Weights::load(&ctx, std::path::Path::new(path), |_| {})?;
        eprintln!("loaded {:.2} GB of weights in {:.1} s (qwen4 P0, launches of {tmax})", w.bytes as f64 / 1e9, t0.elapsed().as_secs_f64());
        let capacity = capacity.next_multiple_of(w.spec.qsa.compress);
        Ok(Self(Session::new(&ctx, w, capacity, tmax, tmax)?))
    }
}

pub(super) fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

impl XmScorer for Q4Xm {
    fn reset(&mut self) -> Result<()> {
        self.0.reset()
    }
    fn prefill_next(&mut self, ids: &[u32]) -> Result<u32> {
        Ok(argmax(&self.0.prefill(ids)?))
    }
    fn step_next(&mut self, id: u32) -> Result<u32> {
        Ok(argmax(&self.0.step(id)?))
    }
    fn score(&mut self, ids: &[u32], first: usize) -> Result<(Vec<Option<f64>>, f64)> {
        let t0 = std::time::Instant::now();
        let mut tp = None;
        let mut nll = Vec::with_capacity(ids.len() - first);
        self.0.score(ids, first, |k, l| {
            tp.get_or_insert_with(|| t0.elapsed().as_secs_f64() * 1e3);
            nll.push(token_nll(l, ids[k]));
            Ok(())
        })?;
        Ok((nll, tp.unwrap_or(0.0)))
    }
}

/// `-ln softmax(logits)[t]` in f64, or None when a logit is not finite or `t` is outside the vocabulary.
pub(super) fn token_nll(logits: &[f32], t: u32) -> Option<f64> {
    let want = *logits.get(t as usize)? as f64;
    // A masked logit of -inf contributes nothing; NaN or +inf anywhere, or a -inf target, is rejected.
    if !want.is_finite() || logits.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
        return None;
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();
    Some(max + sum.ln() - want)
}

#[cfg(test)]
#[test]
pub(super) fn xm_token_nll_is_exact_and_rejects_bad_logits() {
    assert!((token_nll(&[0.0; 4], 2).unwrap() - 4f64.ln()).abs() < 1e-12);
    // Large logits do not overflow: p(1) = 1 / (e + 1).
    let n = token_nll(&[1000.0, 999.0], 1).unwrap();
    assert!((n - (1.0 + (1.0 + (-1.0f64).exp()).ln())).abs() < 1e-9, "{n}");
    assert!((token_nll(&[0.0, f32::NEG_INFINITY], 0).unwrap()).abs() < 1e-12);
    assert!(token_nll(&[0.0, f32::NEG_INFINITY], 1).is_none());
    assert!(token_nll(&[0.0, f32::NAN], 0).is_none());
    assert!(token_nll(&[0.0, f32::INFINITY], 0).is_none());
    assert!(token_nll(&[0.0; 4], 4).is_none());
}

pub(super) fn cmd_qwen_generate(dir: &str, n: &str, ids: &[String]) -> Result<bool> {
    let n: usize = n.parse().map_err(|_| astral_core::AstralError::Invalid("n must be a number".into()))?;
    let prompt: Vec<u32> = ids.iter().filter_map(|t| t.parse().ok()).collect();
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let t0 = std::time::Instant::now();
    let w = astral_model::qwen35::load(&ctx, std::path::Path::new(dir))?;
    eprintln!("loaded {:.2} GB in {:.1} s ({} MXFP4 blocks re-encoded)", w.bytes as f64 / 1e9, t0.elapsed().as_secs_f64(), w.reencoded_blocks);
    let warm: usize = astral_core::settings::var("ASTRAL_WARM_PREFILL").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut s = astral_model::qwen35::Session::new(&ctx, w, (prompt.len() + n + 1).max(warm).min(8192) as u32)?;
    if warm > 0 {
        let toks: Vec<u32> = prompt.iter().cycle().take(warm).copied().collect();
        s.prefill(&toks)?;
        s.reset()?;
        let t = std::time::Instant::now();
        s.prefill(&toks)?;
        println!("prefill {warm} tokens: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        s.reset()?;
    }
    let t1 = std::time::Instant::now();
    let mut next = if astral_core::settings::var_os("ASTRAL_NO_PREFILL").is_some() {
        let mut x = 0;
        for &t in &prompt {
            x = s.step(t)?;
        }
        x
    } else {
        s.prefill(&prompt)?
    };
    let tp = t1.elapsed().as_secs_f64();
    let mut out = vec![next];
    let t2 = std::time::Instant::now();
    for _ in 1..n {
        next = s.step(next)?;
        out.push(next);
    }
    let td = t2.elapsed().as_secs_f64();
    println!("tokens: {out:?}");
    println!("prompt {} tok in {:.3} s; decode {} tok at {:.1} tok/s", prompt.len(), tp, n.saturating_sub(1), (n.saturating_sub(1)) as f64 / td.max(1e-9));
    Ok(true)
}

pub(super) fn cmd_generate(path: &str, n: &str, ids: &[String]) -> Result<bool> {
    let n: usize = n.parse().map_err(|_| astral_core::AstralError::Invalid("n must be a number".into()))?;
    // `@file`: whitespace-separated ids from a file (a 200K-token prompt exceeds ARG_MAX).
    let from_file: Vec<String> = match ids {
        [one] if one.starts_with('@') => std::fs::read_to_string(&one[1..])?.split_whitespace().map(str::to_string).collect(),
        _ => Vec::new(),
    };
    let ids = if from_file.is_empty() { ids } else { &from_file[..] };
    let prompt: Vec<u32> = ids.iter().filter_map(|t| t.parse().ok()).collect();
    if prompt.is_empty() {
        return Err(astral_core::AstralError::Invalid("no token ids".into()));
    }
    let warm_len: usize = astral_core::settings::var("ASTRAL_WARM_PREFILL").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let cap = astral_core::settings::var("ASTRAL_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or((prompt.len() + n + 1).max(warm_len).min(astral_model::inkling::MAX_CONTEXT_KV8 as usize) as u32);
    let mut s = load_session(path, cap)?;
    if let Ok(w) = astral_core::settings::var("ASTRAL_TOUCH") {
        s.touch(&w)?;
    }
    if let Ok(warm) = astral_core::settings::var("ASTRAL_WARM_PREFILL") {
        // Time a prefill of `warm` tokens of the prompt repeated (cold start excluded).
        let k: usize = warm.parse().unwrap_or(512);
        let toks: Vec<u32> = prompt.iter().cycle().take(k).copied().collect();
        s.prefill(&toks)?;
        s.reset()?;
        let t = std::time::Instant::now();
        s.prefill(&toks)?;
        println!("prefill {k} tokens: {:.1} ms ({:.0} tok/s)", t.elapsed().as_secs_f64() * 1e3, k as f64 / t.elapsed().as_secs_f64());
        s.reset()?;
    }
    let t0 = std::time::Instant::now();
    let mut next = if astral_core::settings::var_os("ASTRAL_NO_PREFILL").is_some() {
        let mut n = 0;
        for &t in &prompt {
            n = s.step(t)?;
        }
        n
    } else {
        s.prefill(&prompt)?
    };
    let tp = t0.elapsed().as_secs_f64();
    let mut out = vec![next];
    let t1 = std::time::Instant::now();
    for _ in 1..n {
        next = s.step(next)?;
        out.push(next);
    }
    let td = t1.elapsed().as_secs_f64();
    println!("tokens: {out:?}");
    println!("prompt {} tok in {:.3} s; decode {} tok at {:.1} tok/s", prompt.len(), tp, n - 1, (n - 1) as f64 / td.max(1e-9));
    Ok(true)
}

/// One manifest line: name, sorted unique lengths, token ids.
pub(super) type ManifestJob = (String, Vec<usize>, Vec<u32>);

/// Reads a `name<TAB>L1,L2,..<TAB>ids` manifest; returns the jobs and the largest length.
pub(super) fn read_manifest(manifest: &str) -> Result<(Vec<ManifestJob>, usize)> {
    let bad = |m: String| astral_core::AstralError::Invalid(m);
    let text = std::fs::read_to_string(manifest)?;
    let mut jobs: Vec<ManifestJob> = Vec::new();
    let mut cap = 0;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut f = line.splitn(3, '\t');
        let (Some(name), Some(lens), Some(ids)) = (f.next(), f.next(), f.next()) else {
            return Err(bad(format!("{manifest}: expected name<TAB>lengths<TAB>ids, got {line:?}")));
        };
        // The commands make file names of it.
        if name.is_empty() || name.starts_with('.') || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b)) {
            return Err(bad(format!("{manifest}: sequence name {name:?}: letters, digits, '_', '-' and '.' only, and no '.' first")));
        }
        let ids = ids.split_whitespace().map(|t| t.parse::<u32>().map_err(|_| bad(format!("{name}: bad token id {t:?}")))).collect::<Result<Vec<_>>>()?;
        let mut lens = lens.split(',').map(|t| t.trim().parse::<usize>().map_err(|_| bad(format!("{name}: bad length {t:?}")))).collect::<Result<Vec<_>>>()?;
        lens.sort_unstable();
        lens.dedup();
        match (lens.first(), lens.last()) {
            (Some(&lo), Some(&hi)) if lo > 0 && hi <= ids.len() => cap = cap.max(hi),
            _ => return Err(bad(format!("{name}: lengths must be in 1..={}", ids.len()))),
        }
        jobs.push((name.to_string(), lens, ids));
    }
    if jobs.is_empty() {
        return Err(bad(format!("{manifest}: no sequences")));
    }
    Ok((jobs, cap))
}

// The two dump paths can hold capacity fixed when comparing identical verify and decode prefixes.
pub(super) fn dump_capacity(default: usize) -> Result<u32> {
    if let Some(value) = astral_core::settings::var_os("ASTRAL_DUMP_CONTEXT") {
        return value
            .to_str()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| v as usize >= default)
            .ok_or_else(|| astral_core::AstralError::Invalid(format!("ASTRAL_DUMP_CONTEXT must be at least {default}")));
    }
    Ok(default as u32)
}

/// `dump-final-logits <model> <manifest> <out dir>`: raw logits after the first L tokens of a
/// sequence, once from token-by-token steps (`<name>_<L>.step.f32`) and once from a batched
/// prefill of the same L tokens (`<name>_<L>.prefill.f32`), and for every length after the first
/// along the serving path: prefill the first length, then decode steps (`<name>_<L>.decode.f32`);
/// little-endian f32 over the model vocabulary. Each manifest line is `name<TAB>L1,L2,...<TAB>ids...`. Pairs with
/// `bench/llamacpp_compare/final_logits.cpp` (the same files from llama.cpp) and
/// `logit_compare.py`.
pub(super) fn cmd_dump_final_logits(path: &str, manifest: &str, out: &str) -> Result<bool> {
    let (jobs, cap) = read_manifest(manifest)?;
    std::fs::create_dir_all(out)?;
    let save = |name: &str, len: usize, kind: &str, v: &[f32]| -> Result<()> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{out}/{name}_{len}.{kind}.f32"), bytes)?;
        Ok(())
    };
    let capacity = dump_capacity(cap + 8)?;
    let mut s = load_session(path, capacity)?;
    if astral_core::settings::var_os("ASTRAL_DUMP_CONTEXT").is_some() {
        println!("dump context {}", s.capacity());
    }
    // ASTRAL_DUMP_KINDS (default "step,prefill,decode") selects the paths, e.g. "prefill,decode"
    // at lengths where stepping from the first token takes too long.
    let kinds = astral_core::settings::var("ASTRAL_DUMP_KINDS").unwrap_or_else(|_| "step,prefill,decode".into());
    let want = |k: &str| kinds.split(',').any(|x| x.trim() == k);
    for (name, lens, ids) in &jobs {
        if want("step") {
            s.reset()?;
            let mut next = 0;
            for (i, &t) in ids[..lens[lens.len() - 1]].iter().enumerate() {
                s.step(t)?;
                if lens.get(next) == Some(&(i + 1)) {
                    save(name, i + 1, "step", &s.logits()?)?;
                    next += 1;
                }
            }
        }
        if want("prefill") {
            for &len in lens {
                s.reset()?;
                s.prefill(&ids[..len])?;
                save(name, len, "prefill", &s.logits()?)?;
            }
        }
        if !want("decode") {
            println!("{name}: {} lengths up to {}", lens.len(), lens[lens.len() - 1]);
            continue;
        }
        // The serving path: prefill the first length (the prompt), then one decode step per token.
        s.reset()?;
        s.prefill(&ids[..lens[0]])?;
        let mut next = 1;
        for (i, &t) in ids.iter().enumerate().take(lens[lens.len() - 1]).skip(lens[0]) {
            s.step(t)?;
            if lens.get(next) == Some(&(i + 1)) {
                save(name, i + 1, "decode", &s.logits()?)?;
                next += 1;
            }
        }
        println!("{name}: {} lengths up to {}", lens.len(), lens[lens.len() - 1]);
    }
    Ok(true)
}

/// `t45-diff <model> <p> <k> <ids...|@file>`: T45, decode vs verify at one position. After the
/// same prefill of `ids[..p]`: (A) one decode step of `ids[p]` and (B) one (k + 1)-token pass of
/// `ids[p..=p + k]` (a verify pass's kernels), both eager with every layer slot's output captured.
/// One JSON line per slot comparing row 0 (max |a - b|, bit-identical or not), then the first
/// slot that differs. With `ASTRAL_T45_TAP=1 ASTRAL_TAP_LAYER=l` also the debug taps inside
/// layer l (row 0; the debug mode unfuses some kernels in both runs alike).
pub(super) fn cmd_t45_diff(path: &str, p: &str, k: &str, ids: &[String]) -> Result<bool> {
    let bad = |m: String| astral_core::AstralError::Invalid(m);
    let ids = read_ids(ids)?;
    let p: usize = p.parse().map_err(|_| bad("p must be a number".into()))?;
    let k: usize = k.parse().map_err(|_| bad("k must be a number".into()))?;
    if p == 0 || k == 0 || k > 7 || p + k + 1 > ids.len() {
        return Err(bad(format!("t45-diff: need 1 <= p, 1 <= k <= 7, p + k + 1 <= {}", ids.len())));
    }
    let taps = astral_core::settings::var_os("ASTRAL_T45_TAP").is_some();
    let mut s = load_session(path, (p + k + 16) as u32)?;
    type Caps = (Vec<(usize, Vec<f32>)>, Vec<(&'static str, Vec<f32>)>);
    let mut run = |n: usize| -> Result<Caps> {
        s.reset()?;
        s.capture = false;
        s.set_debug(false);
        s.prefill(&ids[..p])?;
        s.capture = true;
        s.set_debug(taps);
        if n == 1 {
            s.step(ids[p])?;
        } else {
            s.prefill(&ids[p..p + n])?;
        }
        let c = std::mem::take(&mut s.captured);
        let d = s.take_debug();
        s.capture = false;
        s.set_debug(false);
        Ok((c, d))
    };
    let (ca, da) = run(1)?;
    let (cb, db) = run(k + 1)?;
    if ca.len() != cb.len() {
        return Err(bad(format!("t45-diff: {} vs {} captured slots", ca.len(), cb.len())));
    }
    let cmp = |a: &[f32], b: &[f32]| -> (f64, bool) {
        let n = a.len().min(b.len());
        let m = a[..n].iter().zip(&b[..n]).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max);
        (m, a[..n].iter().zip(&b[..n]).all(|(x, y)| x.to_bits() == y.to_bits()))
    };
    let mut first = None;
    let mut tap_bad = false;
    for (i, ((sa, va), (sb, vb))) in ca.iter().zip(&cb).enumerate() {
        let d = va.len();
        // Row 0 of the (k + 1)-row capture; a slot or length mismatch counts as a difference.
        let (m, same) = cmp(va, &vb[..d.min(vb.len())]);
        let same = same && sa == sb && d > 0 && vb.len() == d * (k + 1);
        if !same && first.is_none() {
            first = Some((i, *sa));
        }
        println!("{}", serde_json::json!({"visit": i, "slot": sa, "slot_b": sb, "max_abs": m, "identical": same}));
    }
    if da.len() != db.len() {
        return Err(bad(format!("t45-diff: {} vs {} taps", da.len(), db.len())));
    }
    for ((na, va), (nb, vb)) in da.iter().zip(&db) {
        let (m, same) = cmp(va, vb);
        let same = same && na == nb && !va.is_empty() && vb.len() >= va.len();
        tap_bad |= !same;
        println!("{}", serde_json::json!({"tap": na, "tap_b": nb, "max_abs": m, "identical": same}));
    }
    match first {
        Some((i, slot)) => println!("first difference: visit {i} (slot {slot}) of {}", ca.len()),
        None => println!("row 0 identical in all {} slots", ca.len()),
    }
    Ok(!ca.is_empty() && first.is_none() && !tap_bad)
}

/// `ls-diag <model> <first> <ids...|@file>`: loop self-speculation diagnosis (`ASTRAL_LS_DIAG=1`;
/// without it the per-pass picks are empty, the control that the diagnosis leaves the
/// full-depth picks unchanged), teacher-forced. Prefills the first `first` tokens, then feeds the rest one decode
/// step at a time; per step one JSON line with the position, the full-depth greedy pick, the pick
/// after each earlier pass (coda and head on that pass's output, real coda history) and the next
/// token of the sequence (`ASTRAL_LS_GEN=n`: then n more steps fed with the full-depth picks).
/// Ends with the agreement of each pass's pick with the full-depth one.
pub(super) fn cmd_ls_diag(path: &str, first: &str, ids: &[String]) -> Result<bool> {
    let bad = |m: String| astral_core::AstralError::Invalid(m);
    let prompt = read_ids(ids)?;
    let first: usize = first.parse().ok().filter(|&f: &usize| f >= 1 && f < prompt.len()).ok_or_else(|| bad(format!("first must be in 1..{}", prompt.len())))?;
    // ASTRAL_LS_GEN=n: after the sequence, n more steps on the full-depth greedy picks.
    let extra: usize = astral_core::settings::var("ASTRAL_LS_GEN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut s = load_session(path, (prompt.len() + extra + 8) as u32)?;
    s.prefill(&prompt[..first])?;
    let (mut n, mut agree) = (0usize, Vec::<usize>::new());
    let t0 = std::time::Instant::now();
    let (mut t, mut tok) = (first, prompt[first]);
    loop {
        let r = s.step(tok)?;
        let picks = s.ls_picks()?.unwrap_or_default();
        agree.resize(picks.len(), 0);
        for (a, &p) in agree.iter_mut().zip(&picks) {
            *a += usize::from(p == r);
        }
        n += 1;
        let next = if t + 1 < prompt.len() {
            Some(prompt[t + 1])
        } else if t + 1 < prompt.len() + extra {
            Some(r)
        } else {
            None
        };
        println!("{{\"pos\":{t},\"final\":{r},\"picks\":{picks:?},\"next\":{},\"generated\":{}}}", next.map_or("null".into(), |v| v.to_string()), t >= prompt.len());
        match next {
            Some(x) => (t, tok) = (t + 1, x),
            None => break,
        }
    }
    let rates: Vec<String> = agree.iter().map(|&a| format!("{:.4}", a as f64 / n.max(1) as f64)).collect();
    eprintln!("ls-diag: {n} steps in {:.1} s; agreement with the full depth by pass: [{}]", t0.elapsed().as_secs_f64(), rates.join(", "));
    Ok(true)
}

/// `cmp-prefill <gguf> <ids...|@file>`: last-token logits of a batched prefill vs feeding the
/// same tokens one decode step at a time (max |diff|, argmax of each).
pub(super) fn cmd_cmp_prefill(path: &str, ids: &[String]) -> Result<bool> {
    let prompt = read_ids(ids)?;
    let mut s = load_session(path, (prompt.len() + 8) as u32)?;
    for &t in &prompt {
        s.step(t)?;
    }
    let a = s.logits()?;
    s.reset()?;
    s.prefill(&prompt)?;
    let b = s.logits()?;
    if a.iter().chain(&b).any(|x| !x.is_finite()) {
        return Err(astral_core::AstralError::Invalid("cmp-prefill: non-finite logits".into()));
    }
    let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m });
    let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("{} tokens: max |logit diff| {diff:.4}; argmax step {:?} prefill {:?}", prompt.len(), am(&a), am(&b));
    // Where the difference sits: within 16 of the top logit (the tokens with any probability)
    // and over the whole vocabulary, plus KL(step || prefill) in nats.
    let top = am(&a).1;
    let (mut near, mut near_i, mut far_i) = (0f32, 0usize, 0usize);
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let d = (x - y).abs();
        if *x > top - 16.0 && d > near {
            near = d;
            near_i = i;
        }
        if d >= diff {
            far_i = i;
        }
    }
    let lse = |v: &[f32]| {
        let m = v.iter().fold(f32::MIN, |m, &x| m.max(x)) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (la, lb) = (lse(&a), lse(&b));
    let kl: f64 = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| {
            let pa = x as f64 - la;
            pa.exp() * (pa - (y as f64 - lb))
        })
        .sum();
    println!(
        "  near-top max |diff| {near:.4} at {near_i} (step {:.3} prefill {:.3}); largest at {far_i} (step {:.3} prefill {:.3}); KL(step||prefill) {kl:.3e}",
        a[near_i], b[near_i], a[far_i], b[far_i]
    );
    Ok(true)
}

/// `trace <model> <manifest> <out dir>`: read-only probes of the looped forward pass
/// (docs/trace.md). Each manifest sequence is fed token by token; the step that consumes token
/// L - 1 for each listed length L is probed. Writes `<out dir>/trace.jsonl` (one record per layer
/// visit and one for the head, per probed position) and the probed step's final logits as
/// `<out dir>/<name>_<L>.trace.f32` (same format as dump-final-logits). The attention output is
/// recomputed from the V cache at the first probed position of each sequence, or at every
/// one with ASTRAL_TRACE_VALIDATE=all.
pub(super) fn cmd_trace(path: &str, manifest: &str, out: &str) -> Result<bool> {
    use std::io::Write;
    let (jobs, cap) = read_manifest(manifest)?;
    std::fs::create_dir_all(out)?;
    let all = astral_core::settings::var("ASTRAL_TRACE_VALIDATE").is_ok_and(|v| v == "all");
    let mut s = load_session(path, (cap + 8) as u32)?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}/trace.jsonl"))?);
    let t0 = std::time::Instant::now();
    // ASTRAL_TRACE_PREFILL=1: prefill up to the first probed step instead of stepping there.
    let prefill = astral_core::settings::var_os("ASTRAL_TRACE_PREFILL").is_some();
    for (name, lens, ids) in &jobs {
        s.reset()?;
        let mut next = 0;
        let skip = if prefill { lens[0] - 1 } else { 0 };
        if skip > 0 {
            s.prefill(&ids[..skip])?;
        }
        for (i, &t) in ids[..lens[lens.len() - 1]].iter().enumerate().skip(skip) {
            let probe = lens.get(next) == Some(&(i + 1));
            if probe {
                s.arm_probe()?;
            }
            s.step(t)?;
            if probe {
                let recs = s.probe_report(t, ids.get(i + 1).copied(), all || next == 0)?;
                for mut r in recs {
                    r["seq"] = serde_json::json!(name);
                    r["len"] = serde_json::json!(i + 1);
                    writeln!(f, "{r}")?;
                }
                let bytes: Vec<u8> = s.logits()?.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(format!("{out}/{name}_{}.trace.f32", i + 1), bytes)?;
                next += 1;
            }
        }
        eprintln!("{name}: {} positions ({:.1} s)", lens.len(), t0.elapsed().as_secs_f64());
    }
    f.flush()?;
    Ok(true)
}

/// `dump-verify-logits <model> <checkpoint dir> <k> <manifest> <out dir>`: logits of DSpark verify
/// passes. Each sequence is prefilled up to its first length (the prompt), then speculative
/// rounds of k drafts (k + 1 rows per verify pass; needs ASTRAL_SPEC_FIXED=1) accept along the
/// manifest sequence. Every later length is the output of exactly one verify row whose inputs
/// were all accepted tokens; that row's logits go to `<name>_<L>.verify<k>.f32` and a line
/// `name, length, row, rows` to `<out dir>/verify<k>.tsv`.
pub(super) fn cmd_dump_verify_logits(path: &str, dir: &str, k: &str, manifest: &str, out: &str) -> Result<bool> {
    let bad = |m: String| astral_core::AstralError::Invalid(m);
    let k: usize = k.parse().map_err(|_| bad("k must be a number".into()))?;
    if astral_core::settings::var_os("ASTRAL_SPEC_FIXED").is_none() {
        return Err(bad("dump-verify-logits: set ASTRAL_SPEC_FIXED=1 so every round verifies k drafts".into()));
    }
    use std::io::Write;
    let (jobs, cap) = read_manifest(manifest)?;
    // With all-row evidence, save the real draft inputs and every LM-head row, including
    // rows after the rejected draft. The usual files still follow the committed sequence.
    let all_rows = astral_core::settings::var_os("ASTRAL_DUMP_VERIFY_ALL_ROWS").is_some();
    if all_rows
        && jobs.iter().any(|(name, lens, ids)| name.is_empty() || !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c)) || lens.len() < 2 || ids.len() < lens[lens.len() - 1] + k + 1)
    {
        return Err(bad("all-row verify requires safe case names, decode positions and a full draft of trailing tokens".into()));
    }
    std::fs::create_dir_all(out)?;
    let row_dir = format!("{out}/rows");
    let mut evidence = if all_rows {
        std::fs::create_dir(&row_dir)?;
        Some(std::io::BufWriter::new(std::fs::File::create(format!("{row_dir}/rounds.jsonl"))?))
    } else {
        None
    };
    let capacity = dump_capacity(cap + k + 16)?;
    let mut s = load_session(path, capacity)?;
    if astral_core::settings::var_os("ASTRAL_DUMP_CONTEXT").is_some() {
        println!("dump context {}", s.capacity());
    }
    s.enable_spec(std::path::Path::new(dir), k)?;
    let mut index = String::new();
    for (name, lens, ids) in &jobs {
        s.reset()?;
        s.spec_force(ids)?;
        s.spec_begin(&ids[..lens[0]])?;
        let mut p = lens[0];
        let mut want = lens[1..].iter().copied().peekable();
        while want.peek().is_some() {
            let inputs = if all_rows { Some(s.spec_next_inputs()?) } else { None };
            let got = s.spec_next()?;
            let c = got.len();
            if c == 0 {
                return Err(bad(format!("{name}: context full at position {p}")));
            }
            let end = ids.len().min(p + 1 + c);
            if p + 1 < end && got[..end - p - 1] != ids[p + 1..end] {
                return Err(bad(format!("{name}: round at {p} did not follow the forced sequence")));
            }
            let rows = s.spec_round_logits()?;
            if rows.len() != k + 1 {
                return Err(bad(format!("{name}: round at {p} verified {} rows, expected {}", rows.len(), k + 1)));
            }
            if let (Some(inputs), Some(evidence)) = (inputs, evidence.as_mut()) {
                if inputs.len() != rows.len() || inputs[..c] != ids[p..p + c] || got != ids[p + 1..p + c + 1] {
                    return Err(bad(format!("{name}: round at {p} did not commit the frozen prefix")));
                }
                for (row, logits) in rows.iter().enumerate() {
                    let len = p + row + 1;
                    let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
                    std::fs::write(format!("{row_dir}/{name}_r{p}_{len}.verify{k}.f32"), bytes)?;
                }
                writeln!(evidence, "{}", serde_json::json!({"case": name, "pos": p, "inputs": inputs, "outputs": got}))?;
            }
            while let Some(l) = want.next_if(|&l| l <= p + c) {
                let row = l - p - 1;
                let bytes: Vec<u8> = rows[row].iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(format!("{out}/{name}_{l}.verify{k}.f32"), bytes)?;
                index.push_str(&format!("{name}\t{l}\t{row}\t{}\n", k + 1));
            }
            p += c;
        }
        println!("{name}: {} lengths up to {}", lens.len() - 1, lens[lens.len() - 1]);
    }
    if let Some(evidence) = evidence.as_mut() {
        evidence.flush()?;
    }
    std::fs::write(format!("{out}/verify{k}.tsv"), index)?;
    Ok(true)
}

/// One turn of `prefix-check`: what the request starts with, and what came out.
struct PrefixTurn {
    name: &'static str,
    prompt: Vec<u32>,
    draft: bool,
    salt: u64,
    /// Stop the prefill after this many blocks (a client that left).
    cancel: Option<usize>,
}

/// Prompt tokens reused, the bits of the logits after the prefill, and the tokens generated.
type PrefixOut = (usize, Vec<u32>, Vec<u32>);

fn prefix_turn(s: &mut astral_model::inkling::Session, t: &PrefixTurn, n: usize) -> Result<PrefixOut> {
    let cached = s.begin_request(&t.prompt, t.draft, t.salt)?;
    let rest = &t.prompt[cached..];
    let asked = std::cell::Cell::new(0usize);
    // A block asks up to three times: before the target, before the draft, before it counts.
    let stop = || {
        asked.set(asked.get() + 1);
        t.cancel.is_some_and(|c| asked.get() > c * if t.draft { 3 } else { 2 })
    };
    let first = if t.draft { s.spec_begin_cancellable(rest, stop)? } else { s.prefill_cancellable(rest, false, stop)? };
    let Some(mut next) = first else { return Ok((cached, Vec::new(), Vec::new())) };
    let logits = s.logits()?.iter().map(|x| x.to_bits()).collect();
    let mut out = vec![next];
    while out.len() < n {
        if t.draft {
            let r = s.spec_next()?;
            if r.is_empty() {
                break;
            }
            out.extend(r);
        } else {
            next = s.step(next)?;
            out.push(next);
        }
    }
    Ok((cached, logits, out))
}

/// `prefix-check <gguf> <draft dir> <k> <n> <ids... | @file>`: a conversation of growing prompts (at least 60,000 ids; each turn
/// adds the generated tokens and new ones), then edits, a resend, a cancelled prefill, turns without the draft and another
/// client, first with prefix reuse, then twice from position 0. Passes when the logits after every prefill and all generated
/// tokens are the same bits, and the reuse arm reused what it should.
pub(super) fn cmd_prefix_check(path: &str, dir: &str, k: &str, n: &str, ids: &[String]) -> Result<bool> {
    let bad = |m: &str| astral_core::AstralError::Invalid(m.into());
    let k: usize = k.parse().map_err(|_| bad("k must be a number"))?;
    let n: usize = n.parse().map_err(|_| bad("n must be a number"))?;
    let ids = read_ids(ids)?;
    if ids.len() < 60_000 || n < 8 {
        return Err(bad("prefix-check: need 60000 ids and n >= 8"));
    }
    let cap = astral_core::settings::var("ASTRAL_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(81_920u32);
    let mut s = load_session(path, cap)?;
    s.enable_spec(std::path::Path::new(dir), k)?;
    s.set_sampling(Some((1.0, 1.0, 11)))?;
    s.set_prefix_points(4);
    let (mut turns, mut want): (Vec<PrefixTurn>, Vec<PrefixOut>) = (Vec::new(), Vec::new());
    let mut run = |s: &mut astral_model::inkling::Session, t: PrefixTurn, least: usize| -> Result<Vec<u32>> {
        let t0 = std::time::Instant::now();
        let o = prefix_turn(s, &t, n)?;
        println!("{:<14} prompt {:>6} reused {:>6} (at least {least}) {:.2} s", t.name, t.prompt.len(), o.0, t0.elapsed().as_secs_f64());
        if o.0 < least || (least == 0 && o.0 != 0) {
            return Err(bad(&format!("prefix-check: {} reused {} tokens, expected {least}", t.name, o.0)));
        }
        let mut next = t.prompt.clone();
        next.extend(&o.2);
        turns.push(t);
        want.push(o);
        Ok(next)
    };
    let turn = |name, prompt: &[u32], draft| PrefixTurn { name, prompt: prompt.to_vec(), draft, salt: 0, cancel: None };
    let block = |len: usize| (len - 1) / 2048 * 2048;
    // Steps of a tool loop: some shorter than a block, some of several, one that ends on a block boundary.
    let mut at = 5000;
    let mut p = ids[..at].to_vec();
    let mut before = 0;
    for add in [700usize, 90, 2600, 9000, 30, 1500, 12_000, 400] {
        let next = run(&mut s, turn("grow", &p, true), before)?;
        before = block(p.len());
        p = next;
        p.extend(&ids[at..at + add]);
        at += add;
    }
    let pad = p.len().next_multiple_of(2048) - p.len();
    p.extend(&ids[at..at + pad]);
    at += pad;
    run(&mut s, turn("boundary", &p, true), before)?;
    before = block(p.len());
    run(&mut s, turn("resend", &p, true), before)?;
    // A client that leaves during the prefill, then asks again.
    let mut long = p.clone();
    long.extend(&ids[at..at + 9000]);
    run(&mut s, PrefixTurn { cancel: Some(2), ..turn("cancelled", &long, true) }, before)?;
    run(&mut s, turn("again", &long, true), before)?;
    // An edit near the end, one near the start, and a shorter prompt.
    let mut edit = long.clone();
    let mark = long.len() - 200;
    edit[mark] ^= 1;
    run(&mut s, turn("edit late", &edit, true), 2048)?;
    let mut early = long.clone();
    early[4500] ^= 1;
    run(&mut s, turn("edit early", &early, true), 4096)?;
    run(
        &mut s,
        turn(
            "edit first",
            &{
                let mut e = long.clone();
                e[3] ^= 1;
                e
            },
            true,
        ),
        0,
    )?;
    run(&mut s, turn("no draft", &long[..20_000], false), 0)?;
    run(&mut s, turn("no draft more", &long[..23_000], false), block(20_000))?;
    // The state kept without the draft can not serve a request with it.
    run(&mut s, turn("draft again", &long[..26_000], true), 0)?;
    run(&mut s, turn("then without", &long[..29_000], false), block(26_000))?;
    run(&mut s, PrefixTurn { salt: 7, ..turn("other client", &long[..29_000], false) }, 0)?;
    let mut ok = true;
    for arm in ["cold", "cold again"] {
        s.set_prefix_points(0);
        let (mut logits, mut tokens, mut seen) = (0, 0, 0);
        for (t, w) in turns.iter().zip(&want).filter(|(t, _)| t.cancel.is_none()) {
            let o = prefix_turn(&mut s, t, n)?;
            seen += 1;
            logits += usize::from(o.1 == w.1);
            tokens += usize::from(o.2 == w.2);
            if o.0 != 0 || o.1 != w.1 || o.2 != w.2 {
                let same = o.2.iter().zip(&w.2).take_while(|(a, b)| a == b).count();
                println!("{arm}: {} (prompt {}) reused {}, logits same {}, tokens same {same} of {}", t.name, t.prompt.len(), o.0, o.1 == w.1, w.2.len());
            }
        }
        println!("{arm}: logits the same in {logits} of {seen} turns, tokens in {tokens}");
        ok &= logits == seen && tokens == seen;
    }
    println!("prefix-check: {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

/// `spec-generate <gguf> <native checkpoint dir> <k> <n> <ids... | @file>`: greedy generation
/// with DSpark speculative decoding (k drafts verified per round), then the same with plain
/// decoding for comparison (skipped with ASTRAL_SPEC_NO_CHECK=1).
pub(super) fn cmd_spec_generate(path: &str, dir: &str, k: &str, n: &str, ids: &[String]) -> Result<bool> {
    let bad = |m: &str| astral_core::AstralError::Invalid(m.into());
    let k: usize = k.parse().map_err(|_| bad("k must be a number"))?;
    let n: usize = n.parse().map_err(|_| bad("n must be a number"))?;
    let prompt = read_ids(ids)?;
    let cap = astral_core::settings::var("ASTRAL_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or((prompt.len() + n + 64).min(astral_model::inkling::MAX_CONTEXT_KV8 as usize) as u32);
    let mut s = load_session(path, cap)?;
    let t = std::time::Instant::now();
    s.enable_spec(std::path::Path::new(dir), k)?;
    // Diagnostics: accept against a fixed continuation (e.g. another engine's output).
    if let Ok(f) = astral_core::settings::var("ASTRAL_SPEC_FORCE") {
        let cont = read_ids(&[f])?;
        let mut seq = prompt.clone();
        seq.extend(&cont);
        s.spec_force(&seq)?;
        eprintln!("forced continuation: {} tokens", cont.len());
    }
    eprintln!("draft loaded in {:.1} s", t.elapsed().as_secs_f64());
    let reps: usize = astral_core::settings::var("ASTRAL_SPEC_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let mut spec_out = Vec::new();
    for rep in 0..reps {
        s.reset()?;
        let t0 = std::time::Instant::now();
        let first = s.prefill(&prompt)?;
        let tp = t0.elapsed().as_secs_f64();
        s.reset()?;
        let before = s.spec_stats().unwrap_or_default();
        // Session::spec_generate, with the decode loop timed on its own (the prompt's prefill
        // varies by a few tenths of a second at 200K, more than a 64-token decode takes).
        let mut out = vec![s.spec_begin(&prompt)?];
        let t1 = std::time::Instant::now();
        while out.len() < n {
            let r = s.spec_next()?;
            if r.is_empty() {
                break;
            }
            out.extend(r);
        }
        let decode = t1.elapsed().as_secs_f64().max(1e-9);
        s.spec_profile()?;
        out.truncate(n);
        spec_out = out;
        let st = s.spec_stats().unwrap_or_default();
        let (rounds, acc, drafted) = (st.rounds - before.rounds, st.accepted - before.accepted, st.drafted - before.drafted);
        println!(
            "run {rep}: prefill {} tok {:.1} ms; decode {} tok in {:.3} s = {:.1} tok/s; {rounds} rounds, {:.2} tokens/round, acceptance {:.1}% of {drafted} verified drafts",
            prompt.len(),
            tp * 1e3,
            spec_out.len() - 1,
            decode,
            (spec_out.len() - 1) as f64 / decode,
            (spec_out.len() - 1) as f64 / rounds.max(1) as f64,
            100.0 * acc as f64 / drafted.max(1) as f64
        );
        let _ = first;
    }
    println!("spec tokens: {spec_out:?}");
    if astral_core::settings::var_os("ASTRAL_SPEC_NO_CHECK").is_none() {
        s.reset()?;
        let mut next = s.prefill_target(&prompt)?;
        let mut plain = vec![next];
        let t1 = std::time::Instant::now();
        for _ in 1..n {
            next = s.step(next)?;
            plain.push(next);
        }
        let td = t1.elapsed().as_secs_f64();
        println!("plain tokens: {plain:?}");
        let same = spec_out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
        println!("plain decode {} tok at {:.1} tok/s; spec output equals plain greedy for the first {same} / {} tokens", n - 1, (n - 1) as f64 / td.max(1e-9), plain.len());
        // Teacher-forced check: plain decode along the spec tokens; at every position the spec
        // token must be the plain argmax, up to near-ties (logit gap below the batched-vs-decode
        // numerical noise).
        s.reset()?;
        let mut pred = s.prefill_target(&prompt)?;
        let mut logits = s.logits()?;
        let (mut miss, mut worst) = (0usize, 0f32);
        let score_rows = astral_core::settings::var_os("ASTRAL_SPEC_SCORE_ROWS").is_some();
        for (i, &t) in spec_out.iter().enumerate() {
            let gap = logits[pred as usize] - logits[t as usize];
            if !gap.is_finite() || (score_rows && logits.iter().any(|x| !x.is_finite())) {
                return Err(bad("spec-generate: non-finite teacher-forced logits"));
            }
            if t != pred {
                miss += 1;
                worst = worst.max(gap);
            }
            if score_rows {
                println!("teacher-forced pos {i}: token {t} argmax {pred} gap {gap:.9}");
            }
            if i + 1 < spec_out.len() {
                pred = s.step(t)?;
                logits = s.logits()?;
            }
        }
        println!("teacher-forced: spec token != plain argmax at {miss} / {} positions, largest logit gap {worst:.3}", spec_out.len());
    }
    Ok(true)
}
