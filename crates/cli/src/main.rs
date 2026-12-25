// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `astral` command-line tool.
//!
//!   astral hw [--bench | --bench-fresh]   print detected hardware as JSON; --bench reuses a
//!                         cached bandwidth result for this GPU/driver/clocks, --bench-fresh re-measures
//!   astral selftest       run every GPU kernel against its CPU reference
//!   astral gguf-info <model> [--tensors]   summarise model weights (metadata, types, layout)
//!   astral qwen4-inspect <dir> [--capacity a,b] [--chunk n] [--verify k]   Qwen4 spec, tensor catalog and memory plans (headers only)
//!   astral qwen4-ref <dir> <out> [--no-ple] [--layer l --input f] <ids...|@file>   Qwen4 CPU reference logits on the release checkpoint (f64, slow)
//!   astral qwen4-gpu <dir> <out> [--capacity n] [--teacher <ref out>] [--generate n] [--dump-layers a,b [--tmax n] [--kept-only]] [--loop <dir> [--passes T] [--loop-fault f]] [--router] <ids...|@file>   Qwen4 GPU session trace (Q4-08; LQ-R01 looped; LQ-R02 faults; LQ-R02b router)
//!   astral qwen4-draft-ab <target dir> <draft dir> <dump prefix> <out.json> --first p [--step s] <ids...|@file>   Q4-11 DFlash2 tap A/B (CPU draft reference)
//!   astral qwen4-loop-ref <dir> <loop dir> <out> [--passes T] [--anchor-only] [--s-hat m] [--router] <ids...|@file>   LQ-R00 looped-trunk CPU reference (f64, slow)
//!   astral qwen4-txn <dir> <out> [--capacity n] [--kmax K] [--tail n] [--arms txn,gdn,ple,replay,pass,overrun,hist] [--loop <dir> [--passes T]] [--state-commit] <ids...|@file>   Q4-12 device state transaction (k / j matrix, fault controls; LQ-R02 looped; LQ-PW05 state-only commit)
//!   astral qwen4-prof <dir> <out> [--capacity n] [--decode n] [--verify 1,2,4,8] [--reps r] [--gap-ms g] [--loop <dir> [--passes T] | --draft <dir>] <ids...|@file>   LQ-P00 phases for a profiler timeline
//!   astral qwen4-spec <dir> <draft dir | mtp | none> <out> [--capacity n] [--tmax n] [--n N] [--sweep first] [--depth a,b] [--hnorm global,stream] [--rotate r] [--fresh-check i,j] <ids...|@file>   Q4-13 DFlash2 (Q4-13M: native MTP, every hnorm x depth) greedy speculative decoding on the GPU (vs plain greedy; --sweep: proposals at every anchor)
//!   astral qwen4-mtp <dir> <out> [--depth k] [--hnorm global|stream] <ids...|@file>   Q4-13M native MTP on the GPU: the prompt's final trunk streams and each draft step's logits, for qwen4-mtp-ref
//!   astral qwen4-mtp-ref <dir> <gpu out> [--experts nvfp4|bf16]   Q4-13M MTP CPU reference (f64) on the GPU run's trunk streams and drafts; logit differences per step
//!   astral verify-embd <file> <eval_callback.log>   match token_embd rows against a llama.cpp dump
//!   astral verify-model <file> <eval_callback.log>   run the prompt tokens and compare every layer slot
//!   astral generate <model> <n> <token ids...>   greedy decode n tokens, report tok/s
//!   astral xm-score <model> <jobs.jsonl> <out.jsonl>   XM-01 byte-window loss and timing with run receipts
//!   astral serve <model> [--checkpoint <dir>] [options]   the OpenAI-compatible server
//!   astral serve-qwen4 <dir> (--draft <dir> | --no-draft) [options]   the same server for Qwen4 (Q4-15)
//!
//! `<model>` is a `.gguf` file or a safetensors checkpoint directory.
//!   astral kbench <mxfp4-gemv | mxfp4-mma | mxfp4-mma-f16> <n> <k> <b> [iters]   time one kernel (for Nsight Compute)
//!   astral kbench nvfp4-items <n> <k> <x_rows> [iters] [rounds]   K25: decode expert GEMM, baseline vs one-row kernel
//!   astral kbench bf16-shared [n] [k] [slots] [rows] [iters] [rounds]   PW-04: BF16 GEMV, warp-per-row vs shared-matrix (default the LM head, 8 slots)
//!   astral settings [<preset>]   list the ASTRAL_* variables and the values they take, or a preset's values
//!   astral version        print version and build information

#![forbid(unsafe_code)]

mod help;

use astral_core::{settings, Result};
use help::CommandId;
use std::process::ExitCode;

enum CliError {
    Usage { cmd: Option<&'static str>, msg: String },
    Runtime(astral_core::AstralError),
}

impl From<astral_core::AstralError> for CliError {
    fn from(e: astral_core::AstralError) -> Self {
        Self::Runtime(e)
    }
}

fn usage_err(cmd: &'static str, msg: impl Into<String>) -> CliError {
    CliError::Usage { cmd: Some(cmd), msg: msg.into() }
}

fn need_args(spec: &'static help::CommandSpec, rest: &[String], min: usize) -> std::result::Result<(), CliError> {
    if rest.len() < min {
        return Err(usage_err(spec.name, format!("'{}' requires at least {min} argument{}\nUsage: {}", spec.name, if min == 1 { "" } else { "s" }, spec.usage)));
    }
    Ok(())
}

fn dispatch(spec: &'static help::CommandSpec, rest: &[String]) -> std::result::Result<bool, CliError> {
    match spec.id {
        CommandId::Hw => {
            let mut mode = astral_hw::BenchMode::Skip;
            for arg in rest {
                match arg.as_str() {
                    "--bench" => {
                        if !matches!(mode, astral_hw::BenchMode::Fresh) {
                            mode = astral_hw::BenchMode::Cached;
                        }
                    }
                    "--bench-fresh" => mode = astral_hw::BenchMode::Fresh,
                    other => return Err(usage_err("hw", format!("hw: unknown option {other}"))),
                }
            }
            Ok(cmd_hw(mode)?)
        }
        CommandId::Selftest => {
            if let Some(other) = rest.first() {
                return Err(usage_err("selftest", format!("selftest: unexpected argument {other}")));
            }
            Ok(cmd_selftest()?)
        }
        CommandId::Version => {
            if let Some(other) = rest.first() {
                return Err(usage_err("version", format!("version: unexpected argument {other}")));
            }
            cmd_version();
            Ok(true)
        }
        CommandId::Serve => {
            need_args(spec, rest, 1)?;
            cmd_serve(rest)
        }
        CommandId::ServeQwen4 => {
            need_args(spec, rest, 1)?;
            cmd_serve_qwen4(rest)
        }
        CommandId::GgufInfo => {
            need_args(spec, rest, 1)?;
            Ok(cmd_gguf_info(&rest[0], rest[1..].iter().any(|a| a == "--tensors"))?)
        }
        CommandId::Qwen4Inspect => {
            need_args(spec, rest, 1)?;
            Ok(cmd_qwen4_inspect(&rest[0], &rest[1..])?)
        }
        CommandId::VerifyEmbd => {
            need_args(spec, rest, 2)?;
            Ok(cmd_verify_embd(&rest[0], &rest[1])?)
        }
        CommandId::VerifyModel => {
            need_args(spec, rest, 2)?;
            Ok(cmd_verify_model(&rest[0], &rest[1])?)
        }
        CommandId::Score => {
            need_args(spec, rest, 2)?;
            Ok(cmd_score(&rest[0], &rest[1..])?)
        }
        CommandId::DumpLogits => {
            need_args(spec, rest, 3)?;
            Ok(cmd_dump_logits(&rest[0], &rest[1], &rest[2])?)
        }
        CommandId::XmScore => {
            need_args(spec, rest, 3)?;
            Ok(cmd_xm_score(&rest[0], &rest[1], &rest[2])?)
        }
        CommandId::Qwen4Ref => {
            need_args(spec, rest, 3)?;
            Ok(cmd_qwen4_ref(&rest[0], &rest[1], &rest[2..])?)
        }
        CommandId::Qwen4Gpu => {
            need_args(spec, rest, 3)?;
            Ok(cmd_qwen4_gpu(&rest[0], &rest[1], &rest[2..])?)
        }
        CommandId::Qwen4DraftAb => {
            need_args(spec, rest, 5)?;
            Ok(cmd_qwen4_draft_ab(&rest[0], &rest[1], &rest[2], &rest[3], &rest[4..])?)
        }
        CommandId::Qwen4LoopRef => {
            need_args(spec, rest, 4)?;
            Ok(cmd_qwen4_loop_ref(&rest[0], &rest[1], &rest[2], &rest[3..])?)
        }
        CommandId::Qwen4Txn => {
            need_args(spec, rest, 3)?;
            Ok(cmd_qwen4_txn(&rest[0], &rest[1], &rest[2..])?)
        }
        CommandId::Qwen4Prof => {
            need_args(spec, rest, 3)?;
            Ok(cmd_qwen4_prof(&rest[0], &rest[1], &rest[2..])?)
        }
        CommandId::Qwen4Spec => {
            need_args(spec, rest, 4)?;
            Ok(cmd_qwen4_spec(&rest[0], &rest[1], &rest[2], &rest[3..])?)
        }
        CommandId::Qwen4Turns => {
            need_args(spec, rest, 4)?;
            Ok(cmd_qwen4_turns(&rest[0], &rest[1], &rest[2], &rest[3..])?)
        }
        CommandId::Qwen4Mtp => {
            need_args(spec, rest, 3)?;
            Ok(cmd_qwen4_mtp(&rest[0], &rest[1], &rest[2..])?)
        }
        CommandId::Qwen4MtpRef => {
            need_args(spec, rest, 2)?;
            Ok(cmd_qwen4_mtp_ref(&rest[0], &rest[1], &rest[2..])?)
        }
        CommandId::QwenGenerate => {
            need_args(spec, rest, 3)?;
            Ok(cmd_qwen_generate(&rest[0], &rest[1], &rest[2..])?)
        }
        CommandId::Generate => {
            need_args(spec, rest, 3)?;
            Ok(cmd_generate(&rest[0], &rest[1], &rest[2..])?)
        }
        CommandId::DumpFinalLogits => {
            need_args(spec, rest, 3)?;
            Ok(cmd_dump_final_logits(&rest[0], &rest[1], &rest[2])?)
        }
        CommandId::Trace => {
            need_args(spec, rest, 3)?;
            Ok(cmd_trace(&rest[0], &rest[1], &rest[2])?)
        }
        CommandId::DumpVerifyLogits => {
            need_args(spec, rest, 5)?;
            Ok(cmd_dump_verify_logits(&rest[0], &rest[1], &rest[2], &rest[3], &rest[4])?)
        }
        CommandId::CmpPrefill => {
            need_args(spec, rest, 2)?;
            Ok(cmd_cmp_prefill(&rest[0], &rest[1..])?)
        }
        CommandId::LsDiag => {
            need_args(spec, rest, 3)?;
            Ok(cmd_ls_diag(&rest[0], &rest[1], &rest[2..])?)
        }
        CommandId::T45Diff => {
            need_args(spec, rest, 4)?;
            Ok(cmd_t45_diff(&rest[0], &rest[1], &rest[2], &rest[3..])?)
        }
        CommandId::SpecGenerate => {
            need_args(spec, rest, 5)?;
            Ok(cmd_spec_generate(&rest[0], &rest[1], &rest[2], &rest[3], &rest[4..])?)
        }
        CommandId::Settings => {
            if let Some(which) = rest.first() {
                let p = settings::preset(which)?;
                p.values.iter().for_each(|(n, v)| println!("{n}={v}"));
                p.given.iter().for_each(|n| println!("# {n}: from the environment"));
            } else {
                settings::SETTINGS.iter().for_each(|(n, kind)| println!("{n} {kind:?}"));
                settings::PRESETS.iter().for_each(|p| println!("# preset {p}: --ctx {} --tmax {}", p.ctx, p.tmax));
            }
            Ok(true)
        }
        CommandId::Kbench => match rest.first().map(String::as_str) {
            None => Err(usage_err("kbench", format!("kbench: missing mode\nUsage: {}", spec.usage))),
            Some("mxfp4-gemv") if rest.len() >= 4 => Ok(cmd_kbench_mxfp4(&rest[1..], false)?),
            Some("mxfp4-mma") if rest.len() >= 4 => Ok(cmd_kbench_mxfp4(&rest[1..], true)?),
            Some("mxfp4-mma-f16") if rest.len() >= 4 => Ok(cmd_kbench_mxfp4_f16(&rest[1..])?),
            Some("nvfp4-items") if rest.len() >= 4 => Ok(cmd_kbench_nvfp4_items(&rest[1..])?),
            Some("bf16-shared") => Ok(cmd_kbench_bf16_shared(&rest[1..])?),
            Some(m @ ("mxfp4-gemv" | "mxfp4-mma" | "mxfp4-mma-f16" | "nvfp4-items")) => Err(usage_err("kbench", format!("kbench {m}: missing required dimension arguments"))),
            Some(other) => Err(usage_err("kbench", format!("kbench: unknown mode '{other}'"))),
        },
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(first) = args.first().map(String::as_str) else {
        eprintln!("error: missing command");
        eprintln!("Run 'astral --help' for usage.");
        return ExitCode::from(2);
    };

    if help::is_help_flag(first) {
        print!("{}", help::render_root_help());
        return ExitCode::SUCCESS;
    }

    if first == "help" {
        return match args[1..].iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
            [] | ["--help"] | ["-h"] => {
                print!("{}", help::render_root_help());
                ExitCode::SUCCESS
            }
            ["--all"] | ["-a"] => {
                print!("{}", help::render_all_help());
                ExitCode::SUCCESS
            }
            [cmd] => match help::find_command(cmd) {
                Some(spec) => {
                    print!("{}", help::render_command_help(spec));
                    ExitCode::SUCCESS
                }
                None => {
                    eprintln!("error: unknown command '{cmd}'");
                    eprintln!("Run 'astral --help' for core commands, or 'astral help --all' for all commands.");
                    ExitCode::from(2)
                }
            },
            _ => {
                eprintln!("error: invalid arguments for 'help'");
                eprintln!("Usage: astral help [--all | <command>]");
                ExitCode::from(2)
            }
        };
    }

    if first == "--version" || first == "-V" {
        cmd_version();
        return ExitCode::SUCCESS;
    }

    let Some(spec) = help::find_command(first) else {
        eprintln!("error: unknown command '{first}'");
        eprintln!("Run 'astral --help' for core commands, or 'astral help --all' for all commands.");
        return ExitCode::from(2);
    };

    if args[1..].iter().any(|a| help::is_help_flag(a)) {
        print!("{}", help::render_command_help(spec));
        return ExitCode::SUCCESS;
    }

    match dispatch(spec, &args[1..]) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(CliError::Usage { cmd, msg }) => {
            eprintln!("error: {msg}");
            match cmd {
                Some(name) => eprintln!("Run 'astral {name} --help' for more information."),
                None => eprintln!("Run 'astral --help' for usage."),
            }
            ExitCode::from(2)
        }
        Err(CliError::Runtime(e)) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_version() {
    println!("astral {}", env!("CARGO_PKG_VERSION"));
    println!("kernels built for: {:?}", astral_kernels::BUILT_ARCHS);
    println!("nvcc: {}", astral_kernels::NVCC_VERSION);
}

fn cmd_hw(mode: astral_hw::BenchMode) -> Result<bool> {
    let report = astral_hw::probe(mode)?;
    println!("{}", serde_json::to_string_pretty(&report).expect("report serialises"));
    Ok(true)
}

fn cmd_selftest() -> Result<bool> {
    let n = astral_gpu::Device::count()?;
    if n == 0 {
        eprintln!("no CUDA devices found");
        return Ok(false);
    }
    let dev = astral_gpu::Device::get(0)?;
    println!("device 0: {} (cc {:?})", dev.name()?, dev.compute_capability()?);
    let ctx = astral_gpu::Context::new(dev)?;
    let results = astral_testing::selftest::run(&ctx)?;
    let mut all = true;
    for r in &results {
        all &= r.pass;
        println!("{:<5} {:<20} {:<20} max_scaled_err={:.3e} (tol {:.1e})", if r.pass { "PASS" } else { "FAIL" }, r.kernel, r.case, r.error.max_scaled, r.tolerance);
        if let Some(info) = &r.info {
            println!("      {info}");
        }
    }
    println!("{} / {} cases passed", results.iter().filter(|r| r.pass).count(), results.len());
    Ok(all)
}

/// LQ-F03: device memory used at each mark (`cuMemGetInfo`, device-wide; the queues check the GPU
/// is idle first) and the session's state ledger; false when a ledger item differs from the bytes
/// the session allocated.
fn qwen4_memory(marks: &[(&str, (usize, usize))], sess: &astral_model::qwen4::session::Session, weight_bytes: u64, tmax: usize) -> Result<(serde_json::Value, bool)> {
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
fn cmd_qwen4_gpu(dir: &str, out: &str, args: &[String]) -> Result<bool> {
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
fn cmd_qwen4_draft_ab(target: &str, draft_dir: &str, prefix: &str, out: &str, args: &[String]) -> Result<bool> {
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
fn kept_u32(kept: &[Vec<u32>]) -> Vec<u8> {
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
fn cmd_qwen4_ref(dir: &str, out: &str, ids: &[String]) -> Result<bool> {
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
fn ref_positions(logits: &[f64], v: usize, toks: &[i64]) -> Vec<serde_json::Value> {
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
fn cmd_qwen4_loop_ref(dir: &str, loop_dir: &str, out: &str, args: &[String]) -> Result<bool> {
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
fn cmd_qwen4_txn(dir: &str, out: &str, args: &[String]) -> Result<bool> {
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
fn cmd_qwen4_prof(dir: &str, out: &str, args: &[String]) -> Result<bool> {
    use astral_model::qwen4::session::{LoopWeights, Session, Weights};
    use serde_json::json;
    use std::time::Instant;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-prof: {m}"));
    let (mut capacity, mut decode, mut reps, mut gap_ms) = (0u32, 32usize, 8usize, 300u64);
    let (mut tmax, mut append) = (128usize, 0usize);
    let mut widths = vec![1usize, 2, 4, 8];
    let greedy_verify = match astral_core::settings::var("ASTRAL_PROF_VERIFY").as_deref() {
        Err(_) | Ok("logits") => false,
        Ok("greedy") => true,
        Ok(v) => return Err(bad(format!("ASTRAL_PROF_VERIFY={v}: logits or greedy"))),
    };
    let (mut loop_dir, mut passes, mut draft_dir, mut i) = (None::<String>, None::<u32>, None::<String>, 0usize);
    let (mut steps, mut force) = (None::<Vec<u32>>, None::<String>);
    while i < args.len() && args[i].starts_with("--") {
        let v = args.get(i + 1).ok_or_else(|| bad(format!("{} needs a value", args[i])))?;
        match args[i].as_str() {
            "--capacity" => capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?,
            "--steps" => steps = Some(read_ids(std::slice::from_ref(v))?),
            "--force" => force = Some(v.clone()),
            "--decode" => decode = v.parse().ok().filter(|&d| d > 0).ok_or_else(|| bad(format!("decode {v} (at least 1)")))?,
            "--tmax" => tmax = v.parse().ok().filter(|&t| t > 0).ok_or_else(|| bad(format!("tmax {v}")))?,
            "--append" => append = v.parse().map_err(|_| bad(format!("append {v}")))?,
            "--reps" => reps = v.parse().ok().filter(|&r| r > 0).ok_or_else(|| bad(format!("reps {v}")))?,
            "--gap-ms" => gap_ms = v.parse().map_err(|_| bad(format!("gap {v}")))?,
            "--verify" => widths = v.split(',').map(|x| x.parse().ok().filter(|k| (1..=16).contains(k)).ok_or_else(|| bad(format!("verify width {x} (1..=16)")))).collect::<Result<_>>()?,
            "--loop" => loop_dir = Some(v.clone()),
            "--passes" => passes = Some(v.parse().map_err(|_| bad(format!("passes {v}")))?),
            "--draft" => draft_dir = Some(v.clone()),
            o => return Err(bad(format!("unknown option {o}"))),
        }
        i += 2;
    }
    let ids = read_ids(&args[i..])?;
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
        None if passes.is_some() => return Err(bad("--passes needs --loop".into())),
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
        Some(_) if loop_dir.is_some() => return Err(bad("--draft needs the trunk plan (no --loop)".into())),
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
fn cmd_qwen4_turns(dir: &str, draft_dir: &str, out: &str, args: &[String]) -> Result<bool> {
    use astral_model::qwen4::draft_ref::DraftSpec;
    use astral_model::qwen4::session::{PrefixCache, Session, Weights};
    use serde_json::json;
    use std::time::Instant;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-turns: {m}"));
    let (mut capacity, mut n, mut i, mut tmax, mut chain, mut turns) = (0u32, 128usize, 0usize, 128usize, false, Vec::<usize>::new());
    let mut score = false;
    while i < args.len() && args[i].starts_with("--") {
        if args[i] == "--chain" || args[i] == "--score" {
            chain |= args[i] == "--chain";
            score |= args[i] == "--score";
            i += 1;
            continue;
        }
        let v = args.get(i + 1).ok_or_else(|| bad(format!("{} needs a value", args[i])))?;
        match args[i].as_str() {
            "--capacity" => capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?,
            "--n" => n = v.parse().ok().filter(|&x: &usize| x > 0).ok_or_else(|| bad(format!("n {v}")))?,
            "--tmax" => tmax = v.parse().ok().filter(|t| (1..=8192).contains(t)).ok_or_else(|| bad(format!("tmax {v} (1..=8192)")))?,
            "--turns" => turns = v.split(',').map(|x| x.parse::<usize>().ok().filter(|&t| t > 0)).collect::<Option<Vec<_>>>().ok_or_else(|| bad(format!("turns {v}")))?,
            o => return Err(bad(format!("unknown option {o}"))),
        }
        i += 2;
    }
    let ids = read_ids(&args[i..])?;
    if turns.is_empty() || turns.windows(2).any(|w| w[0] >= w[1]) || turns.last().is_some_and(|&l| l > ids.len()) {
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
        let (start, how) = pc.begin(&mut sess, &prompt)?;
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
            let run = |sess: &mut Session, prefix: &dyn Fn(&mut Session) -> Result<()>| -> Result<(Vec<f64>, Vec<u32>, Vec<Vec<f32>>)> {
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

fn cmd_qwen4_spec(dir: &str, draft_dir: &str, out: &str, args: &[String]) -> Result<bool> {
    use astral_loader::safetensors_set::SafetensorsSet;
    use astral_model::qwen4::draft::ProposalDetail;
    use astral_model::qwen4::draft_ref::DraftSpec;
    use astral_model::qwen4::mtp_ref::HNorm;
    use astral_model::qwen4::session::{Session, Weights};
    use serde_json::json;
    use std::time::Instant;
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-spec: {m}"));
    let (mut capacity, mut n, mut sweep, mut i, mut tmax) = (0u32, 192usize, None::<usize>, 0usize, 128usize);
    let (mut depths, mut hnorms, mut rotate, mut checks, mut mtp_opts) = (vec![3usize], vec![HNorm::Global], 0usize, Vec::<usize>::new(), false);
    while i < args.len() && args[i].starts_with("--") {
        let v = args.get(i + 1).ok_or_else(|| bad(format!("{} needs a value", args[i])))?;
        let list = |v: &str| v.split(',').map(|x| x.parse::<usize>().ok()).collect::<Option<Vec<_>>>().filter(|l| !l.is_empty());
        match args[i].as_str() {
            "--capacity" => capacity = v.parse().map_err(|_| bad(format!("capacity {v}")))?,
            "--n" => n = v.parse().ok().filter(|&x: &usize| x > 0).ok_or_else(|| bad(format!("n {v}")))?,
            "--tmax" => tmax = v.parse().ok().filter(|t| (1..=8192).contains(t)).ok_or_else(|| bad(format!("tmax {v} (1..=8192)")))?,
            "--sweep" => sweep = Some(v.parse().map_err(|_| bad(format!("sweep {v}")))?),
            "--depth" => depths = list(v).filter(|l| !l.contains(&0)).ok_or_else(|| bad(format!("depth {v}")))?,
            "--hnorm" => hnorms = v.split(',').map(HNorm::parse).collect::<Option<Vec<_>>>().ok_or_else(|| bad(format!("hnorm {v} (global or stream)")))?,
            "--rotate" => rotate = v.parse().map_err(|_| bad(format!("rotate {v}")))?,
            "--fresh-check" => checks = list(v).ok_or_else(|| bad(format!("fresh-check {v}")))?,
            o => return Err(bad(format!("unknown option {o}"))),
        }
        mtp_opts |= matches!(args[i].as_str(), "--depth" | "--hnorm" | "--rotate" | "--fresh-check");
        i += 2;
    }
    let ids = read_ids(&args[i..])?;
    let mtp = draft_dir == "mtp";
    let none = draft_dir == "none";
    if (mtp || none) && sweep.is_some() {
        return Err(bad("--sweep takes a DFlash2 draft".into()));
    }
    if !mtp && mtp_opts {
        return Err(bad("--depth, --hnorm, --rotate and --fresh-check take the mtp draft".into()));
    }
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

/// `qwen4-mtp <dir> <out> [--depth k] [--hnorm global|stream] <ids...|@file>`: Q4-13M, the native MTP draft on the GPU
/// session (P0, tmax 128). The prompt is prefilled (launches of 128) with the MTP block attached, so every prompt
/// position enters the block; the greedy next token is the anchor and the block drafts `k` tokens after it
/// ([`Session::propose_mtp`]). Writes `<out>.h.f32` (the prompt's final trunk streams, `[tokens][streams *
/// hidden]`), `<out>.mtp.f32` (each draft step's logits, `[k][vocab]`) and `<out>.json` (ids, anchor, drafts, the
/// hidden norm, bytes, the memory ledger). `qwen4-mtp-ref` recomputes the steps on the CPU from those streams. Any
/// NaN or infinity in what is written fails the run after writing.
fn cmd_qwen4_mtp(dir: &str, out: &str, args: &[String]) -> Result<bool> {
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
fn cmd_qwen4_mtp_ref(dir: &str, gpu_out: &str, args: &[String]) -> Result<bool> {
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
fn cmd_qwen4_inspect(dir: &str, opts: &[String]) -> Result<bool> {
    let bad = |m: String| astral_core::AstralError::Invalid(format!("qwen4-inspect: {m}"));
    let (mut caps, mut chunk, mut verify) = (vec![8192u64, 32_768, 131_072, 204_800], 1024u64, 16u64);
    let mut it = opts.iter();
    while let Some(o) = it.next() {
        let v = it.next().ok_or_else(|| bad(format!("{o} needs a value")))?;
        let num = |s: &str| s.parse::<u64>().map_err(|_| bad(format!("{o}: {s:?} is not a number")));
        match o.as_str() {
            "--capacity" => caps = v.split(',').map(num).collect::<Result<_>>()?,
            "--chunk" => chunk = num(v)?,
            "--verify" => verify = num(v)?,
            _ => return Err(bad(format!("unknown option {o}"))),
        }
    }
    let out = astral_model::qwen4::inspect(std::path::Path::new(dir), &caps, chunk, verify)?;
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    Ok(true)
}

fn cmd_gguf_info(path: &str, list_tensors: bool) -> Result<bool> {
    let g = astral_loader::open_model(path)?;
    let arch = g.architecture().unwrap_or("?").to_string();
    println!("file        {}", g.path.display());
    println!("gguf        v{}  alignment {}  data offset {}  file {} bytes", g.version, g.alignment, g.data_offset, g.file_len);
    println!("arch        {arch}   name {}", g.get("general.name").map(|v| v.summary()).unwrap_or_default());
    println!("tensors     {}   metadata keys {}", g.tensors.len(), g.metadata.len());
    let (gap, data) = g.coverage();
    println!("coverage    {} of {} data bytes are alignment padding", gap, data);
    println!("types:");
    for (ty, (n, bytes)) in g.type_tally() {
        println!("  {ty:<8} {n:>5} tensors  {:>9.3} GB", bytes as f64 / 1e9);
    }
    println!("{arch}.* keys:");
    for (k, v) in &g.metadata {
        if k.starts_with(&format!("{arch}.")) {
            println!("  {k} = {}", v.summary());
        }
    }
    if list_tensors {
        for t in &g.tensors {
            println!("  {:<48} {:<7} {:?}", t.name, t.ty.name(), t.dims);
        }
    }
    Ok(true)
}

fn cmd_verify_embd(path: &str, log_path: &str) -> Result<bool> {
    let g = astral_loader::Gguf::open(path)?;
    let log = std::fs::read_to_string(log_path)?;
    let printed = astral_testing::golden::parse_first(&log, "embd").ok_or_else(|| astral_core::AstralError::Invalid("no `embd` tensor in the dump".into()))?;
    let m = astral_testing::golden::match_embedding_rows(&g, "token_embd.weight", &printed)?;
    println!("printed rows {}  matched token ids {:?}", printed.rows.len(), m.token_ids);
    println!("sum: astral {:.6}  llama.cpp {:.6}  diff {:.3e}", m.our_sum, m.printed_sum, m.our_sum - m.printed_sum);
    let ok = m.pass(1e-5);
    println!("{}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

/// The prompt of the llama.cpp eval-callback dump (identified by `verify-embd`).
const GOLDEN_PROMPT: [u32; 5] = [371, 151451, 149879, 151194, 149884];

fn load_session(path: &str, capacity: u32) -> Result<astral_model::inkling::Session> {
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
fn row_diff<'a>(rows: impl ExactSizeIterator<Item = &'a [f32]>, printed: &astral_testing::golden::PrintedTensor, width: usize) -> Result<f64> {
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

fn ordered_layer_rows(captured: Vec<(usize, Vec<f32>)>, n_slots: usize, n_values: usize) -> Result<Vec<Vec<f32>>> {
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

fn cmd_verify_model(path: &str, log_path: &str) -> Result<bool> {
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
fn verify_model_rejects_incomplete_or_nonfinite_captured_rows() {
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
fn verify_model_rejects_missing_duplicate_or_short_slot_captures() {
    assert_eq!(ordered_layer_rows(vec![(1, vec![2.0]), (0, vec![1.0])], 2, 1).unwrap(), vec![vec![1.0], vec![2.0]]);
    assert!(ordered_layer_rows(vec![(0, vec![1.0])], 2, 1).is_err());
    assert!(ordered_layer_rows(vec![(0, vec![1.0]), (0, vec![2.0])], 2, 1).is_err());
    assert!(ordered_layer_rows(vec![(0, vec![1.0]), (2, vec![2.0])], 2, 1).is_err());
    assert!(ordered_layer_rows(vec![(0, vec![]), (1, vec![2.0])], 2, 1).is_err());
}

/// Teacher-forced: after each token, our greedy pick and the top-2 logit margin.
fn cmd_score(path: &str, ids: &[String]) -> Result<bool> {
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
fn cmd_dump_logits(path: &str, base: &str, out: &str) -> Result<bool> {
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
fn encode_log_probs(logits: &[f32], rec: &mut [u16]) {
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
fn cmd_xm_score(path: &str, jobs_path: &str, out: &str) -> Result<bool> {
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
trait XmScorer {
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
struct Q4Xm(astral_model::qwen4::session::Session);

impl Q4Xm {
    fn load(path: &str, capacity: u32, profile: &str) -> Result<Self> {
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

fn argmax(l: &[f32]) -> u32 {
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
fn token_nll(logits: &[f32], t: u32) -> Option<f64> {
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
fn xm_token_nll_is_exact_and_rejects_bad_logits() {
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

fn cmd_qwen_generate(dir: &str, n: &str, ids: &[String]) -> Result<bool> {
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

fn cmd_generate(path: &str, n: &str, ids: &[String]) -> Result<bool> {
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
type ManifestJob = (String, Vec<usize>, Vec<u32>);

/// Reads a `name<TAB>L1,L2,..<TAB>ids` manifest; returns the jobs and the largest length.
fn read_manifest(manifest: &str) -> Result<(Vec<ManifestJob>, usize)> {
    let bad = |m: String| astral_core::AstralError::Invalid(m);
    let text = std::fs::read_to_string(manifest)?;
    let mut jobs: Vec<ManifestJob> = Vec::new();
    let mut cap = 0;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut f = line.splitn(3, '\t');
        let (Some(name), Some(lens), Some(ids)) = (f.next(), f.next(), f.next()) else {
            return Err(bad(format!("{manifest}: expected name<TAB>lengths<TAB>ids, got {line:?}")));
        };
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
fn dump_capacity(default: usize) -> Result<u32> {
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
fn cmd_dump_final_logits(path: &str, manifest: &str, out: &str) -> Result<bool> {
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
fn cmd_t45_diff(path: &str, p: &str, k: &str, ids: &[String]) -> Result<bool> {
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
fn cmd_ls_diag(path: &str, first: &str, ids: &[String]) -> Result<bool> {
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
fn cmd_cmp_prefill(path: &str, ids: &[String]) -> Result<bool> {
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

/// `serve <model> [--checkpoint <dir>] [--no-draft] [--k N] [--host H] [--port P] [--ctx N]
/// [--name S] [--queue N] [--cors-allow-origin O]`: the OpenAI-compatible server. `<model>` is a `.gguf` file or a
/// safetensors checkpoint directory. The checkpoint directory provides the tokenizer and the
/// DSpark draft (used unless `--no-draft`); it defaults to `<model>` when that is a directory.
fn cmd_serve(a: &[String]) -> std::result::Result<bool, CliError> {
    if a.iter().any(|arg| help::is_help_flag(arg)) {
        print!("{}", help::render_command_help(help::find_command("serve").expect("serve registered")));
        return Ok(true);
    }
    let bad = |m: String| usage_err("serve", m);
    let gguf = a.first().ok_or_else(|| bad("serve: missing model (a .gguf file or a checkpoint directory)".into()))?.clone();
    let mut draft_dir = None::<String>;
    let (mut alt_dir, mut alt_from) = (None::<String>, 4096usize);
    let (mut ckpt, mut draft, mut k, mut host, mut port, mut ctx, mut name, mut queue) = (None::<String>, true, 6usize, "0.0.0.0".to_string(), 8000u16, 8192u32, "inkling-2-mini".to_string(), 64usize);
    let mut cors_allowed_origins = Vec::new();
    let mut i = 1;
    while i < a.len() {
        let val = |i: usize| a.get(i + 1).cloned().ok_or_else(|| bad(format!("serve: {} needs a value", a[i])));
        match a[i].as_str() {
            "--checkpoint" => {
                ckpt = Some(val(i)?);
                i += 1;
            }
            "--no-draft" => draft = false,
            "--draft" => {
                draft_dir = Some(val(i)?);
                i += 1;
            }
            "--draft-alt" => {
                alt_dir = Some(val(i)?);
                i += 1;
            }
            "--alt-from" => {
                alt_from = val(i)?.parse().map_err(|_| bad("serve: --alt-from must be a number".into()))?;
                i += 1;
            }
            "--k" => {
                k = val(i)?.parse().map_err(|_| bad("serve: --k must be a number".into()))?;
                i += 1;
            }
            "--host" => {
                host = val(i)?;
                i += 1;
            }
            "--port" => {
                port = val(i)?.parse().map_err(|_| bad("serve: --port must be a number".into()))?;
                i += 1;
            }
            "--ctx" => {
                ctx = val(i)?.parse().map_err(|_| bad("serve: --ctx must be a number".into()))?;
                i += 1;
            }
            "--name" => {
                name = val(i)?;
                i += 1;
            }
            "--queue" => {
                queue = val(i)?.parse().map_err(|_| bad("serve: --queue must be a number".into()))?;
                i += 1;
            }
            "--cors-allow-origin" => {
                cors_allowed_origins.push(val(i)?);
                i += 1;
            }
            o => return Err(bad(format!("serve: unknown option {o}"))),
        }
        i += 1;
    }
    let ckpt = ckpt.or_else(|| std::path::Path::new(&gguf).is_dir().then(|| gguf.clone()));
    let ckpt = std::path::PathBuf::from(ckpt.ok_or_else(|| bad("serve: --checkpoint <dir> (tokenizer and draft) is required with a .gguf model".into()))?);
    let engine = astral_api::engine::EngineConfig {
        gguf: gguf.into(),
        draft: draft.then(|| draft_dir.map_or_else(|| ckpt.clone(), std::path::PathBuf::from)),
        draft_alt: alt_dir.map(|d| (std::path::PathBuf::from(d), alt_from)),
        k,
        ctx,
        queue,
    };
    astral_api::serve(astral_api::ServerConfig { engine, tokenizer_dir: ckpt, host, port, model_name: name, cors_allowed_origins })?;
    Ok(true)
}

/// Q4-15: `serve-qwen4 <dir> (--draft <dir> | --no-draft) [--ctx N] [--tmax N] [--host H] [--port P] [--name S]
/// [--queue N] [--cors-allow-origin O] [--loop <dir> [--passes T]]`: the OpenAI-compatible server for Qwen4 (tokenizer `<dir>/tokenizer-compat/tokenizer.json`).
/// LQ-R03: `--loop` serves the looped trunk of the Looped-Qwen4 checkpoint in `<dir>` (with `--no-draft`, without ASTRAL_Q4_REUSE).
fn cmd_serve_qwen4(a: &[String]) -> std::result::Result<bool, CliError> {
    if a.iter().any(|arg| help::is_help_flag(arg)) {
        print!("{}", help::render_command_help(help::find_command("serve-qwen4").expect("serve-qwen4 registered")));
        return Ok(true);
    }
    let bad = |m: String| usage_err("serve-qwen4", format!("serve-qwen4: {m}"));
    let dir = std::path::PathBuf::from(a.first().ok_or_else(|| bad("missing checkpoint directory".into()))?);
    let (mut draft, mut no_draft, mut ctx, mut tmax, mut preset) = (None::<String>, false, None::<u32>, None::<usize>, None);
    let (mut host, mut port, mut name, mut queue) = ("0.0.0.0".to_string(), 8000u16, "qwen4-35b-a3b".to_string(), 64usize);
    let (mut loop_dir, mut passes) = (None::<String>, None::<u32>);
    let mut cors_allowed_origins = Vec::new();
    let mut i = 1;
    while i < a.len() {
        let val = |i: usize| a.get(i + 1).ok_or_else(|| bad(format!("{} needs a value", a[i])));
        match a[i].as_str() {
            "--no-draft" => {
                no_draft = true;
                i += 1;
                continue;
            }
            "--draft" => draft = Some(val(i)?.clone()),
            "--ctx" => {
                let v = val(i)?;
                ctx = Some(v.parse().ok().filter(|&c: &u32| c > 0).ok_or_else(|| bad(format!("ctx {v}")))?);
            }
            "--tmax" => {
                let v = val(i)?;
                tmax = Some(v.parse().ok().filter(|t| (1..=8192).contains(t)).ok_or_else(|| bad(format!("tmax {v} (1..=8192)")))?);
            }
            "--preset" => preset = Some(settings::preset(val(i)?).map_err(|e| bad(e.to_string()))?),
            "--host" => host = val(i)?.clone(),
            "--port" => {
                let v = val(i)?;
                port = v.parse().map_err(|_| bad(format!("port {v}")))?;
            }
            "--name" => name = val(i)?.clone(),
            "--queue" => {
                let v = val(i)?;
                queue = v.parse().map_err(|_| bad(format!("queue {v}")))?;
            }
            "--cors-allow-origin" => cors_allowed_origins.push(val(i)?.clone()),
            "--loop" => loop_dir = Some(val(i)?.clone()),
            "--passes" => {
                let v = val(i)?;
                passes = Some(v.parse().ok().filter(|&p: &u32| p > 0).ok_or_else(|| bad(format!("passes {v}")))?);
            }
            o => return Err(bad(format!("unknown option {o}"))),
        }
        i += 2;
    }
    if no_draft == draft.is_some() {
        return Err(bad("give one of --draft <dir> and --no-draft".into()));
    }
    // LQ-R03: the looped trunk (no draft).
    if loop_dir.is_some() && draft.is_some() {
        return Err(bad("--loop takes --no-draft".into()));
    }
    if passes.is_some() && loop_dir.is_none() {
        return Err(bad("--passes needs --loop".into()));
    }
    let looped = loop_dir.map(|d| (std::path::PathBuf::from(d), passes));
    if let Some(p) = preset {
        settings::use_preset(p)?;
    }
    eprintln!("astral: {}", settings::check()?);
    let (ctx, tmax) = (ctx.unwrap_or(preset.map_or(8192, |p| p.ctx)), tmax.unwrap_or(preset.map_or(128, |p| p.tmax)));
    let engine = astral_api::qwen4engine::Qwen4Config { dir: dir.clone(), draft: draft.map(std::path::PathBuf::from), ctx, tmax, queue, looped };
    let tokenizer = dir.join("tokenizer-compat").join("tokenizer.json");
    astral_api::serve_qwen4(astral_api::Qwen4ServerConfig { engine, tokenizer, host, port, model_name: name, cors_allowed_origins })?;
    Ok(true)
}

/// Token ids from the arguments, or from a file of whitespace-separated ids (`@path`).
fn read_ids(ids: &[String]) -> Result<Vec<u32>> {
    let words: Vec<String> = match ids {
        [one] if one.starts_with('@') => std::fs::read_to_string(&one[1..])?.split_whitespace().map(str::to_string).collect(),
        _ => ids.to_vec(),
    };
    let v: Vec<u32> = words.iter().filter_map(|t| t.trim_matches(|c| c == ',' || c == '[' || c == ']').parse().ok()).collect();
    if v.is_empty() {
        return Err(astral_core::AstralError::Invalid("no token ids".into()));
    }
    Ok(v)
}

/// `trace <model> <manifest> <out dir>`: read-only probes of the looped forward pass
/// (docs/trace.md). Each manifest sequence is fed token by token; the step that consumes token
/// L - 1 for each listed length L is probed. Writes `<out dir>/trace.jsonl` (one record per layer
/// visit and one for the head, per probed position) and the probed step's final logits as
/// `<out dir>/<name>_<L>.trace.f32` (same format as dump-final-logits). The attention output is
/// recomputed from the V cache at the first probed position of each sequence, or at every
/// one with ASTRAL_TRACE_VALIDATE=all.
fn cmd_trace(path: &str, manifest: &str, out: &str) -> Result<bool> {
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
fn cmd_dump_verify_logits(path: &str, dir: &str, k: &str, manifest: &str, out: &str) -> Result<bool> {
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

/// `spec-generate <gguf> <native checkpoint dir> <k> <n> <ids... | @file>`: greedy generation
/// with DSpark speculative decoding (k drafts verified per round), then the same with plain
/// decoding for comparison (skipped with ASTRAL_SPEC_NO_CHECK=1).
fn cmd_spec_generate(path: &str, dir: &str, k: &str, n: &str, ids: &[String]) -> Result<bool> {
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

fn cmd_kbench_mxfp4(a: &[String], mma: bool) -> Result<bool> {
    let p = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, k, b, iters) = (p(0, 16384), p(1, 8192), p(2, 1), p(3, 50));
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let (name, r) =
        if mma { ("mxfp4 mma", astral_testing::kbench::gemm_mxfp4_mma(&ctx, n, k, b, iters as u32, false)?) } else { ("mxfp4 gemv", astral_testing::kbench::gemv_mxfp4(&ctx, n, k, b, iters as u32)?) };
    println!("{name} n{n} k{k} b{b}: {:.1} us/call, {:.0} GB/s of weights", r.us_per_call, r.weight_gbps);
    Ok(true)
}

/// K25 kernel check: exit status 0 only if the candidate equals the baseline bit for bit, the
/// baseline matches the f64 reference (normalised error <= 1e-5) and the wrong-layout control
/// misses it (> 1e-2). Timing is reported, not gated here.
fn cmd_kbench_nvfp4_items(a: &[String]) -> Result<bool> {
    let p = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, k, x_rows, iters, rounds) = (p(0, 2304), p(1, 2304), p(2, 1), p(3, 200), p(4, 5));
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let r = astral_testing::kbench::nvfp4_items(&ctx, n, k, x_rows, iters as u32, rounds as u32)?;
    let med = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        s[s.len() / 2]
    };
    let (b, c) = (med(&r.base_us), med(&r.cand_us));
    let gb = |us: f64| r.call_bytes / (us * 1e-6) / 1e9;
    let ok = r.bitwise_equal && r.err_base <= 1e-5 && r.err_wrong > 1e-2;
    println!(
        "nvfp4 items n{n} k{k} x_rows{x_rows}: bitwise {} | ref err {:.2e} (<= 1e-5) | wrong-layout err {:.2e} (> 1e-2) | {}",
        r.bitwise_equal,
        r.err_base,
        r.err_wrong,
        if ok { "CHECKS PASS" } else { "CHECKS FAIL" }
    );
    println!("  base  {b:.2} us ({:.0} GB/s), rounds {:?}", gb(b), r.base_us.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>());
    println!("  items1 {c:.2} us ({:.0} GB/s), rounds {:?}  change {:+.1}%", gb(c), r.cand_us.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(), 100.0 * (c / b - 1.0));
    Ok(ok)
}

fn cmd_kbench_bf16_shared(a: &[String]) -> Result<bool> {
    let p = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, k, slots, rows, iters, rounds) = (p(0, 248320), p(1, 2048), p(2, 8), p(3, 8), p(4, 20), p(5, 5));
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let r = astral_testing::kbench::bf16_shared(&ctx, n, k, slots, rows as u32, iters as u32, rounds as u32)?;
    let med = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        s[s.len() / 2]
    };
    let (b, c) = (med(&r.base_us), med(&r.cand_us));
    let gb = |us: f64| r.weight_bytes / (us * 1e-6) / 1e9;
    let ok = r.bitwise_equal && r.nonzero > slots * n / 2;
    println!("bf16 shared n{n} k{k} slots{slots} B{rows}: bitwise {} | nonzero {} of {} | {}", r.bitwise_equal, r.nonzero, slots * n, if ok { "CHECKS PASS" } else { "CHECKS FAIL" });
    println!("  base   {b:.1} us ({:.0} GB/s of weights), rounds {:?}", gb(b), r.base_us.iter().map(|v| v.round()).collect::<Vec<_>>());
    println!("  shared {c:.1} us ({:.0} GB/s of weights), rounds {:?}  change {:+.1}%", gb(c), r.cand_us.iter().map(|v| v.round()).collect::<Vec<_>>(), 100.0 * (c / b - 1.0));
    Ok(ok)
}

fn cmd_kbench_mxfp4_f16(a: &[String]) -> Result<bool> {
    let p = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, k, b, iters) = (p(0, 16384), p(1, 8192), p(2, 1), p(3, 50));
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let r = astral_testing::kbench::gemm_mxfp4_mma(&ctx, n, k, b, iters as u32, true)?;
    println!("mxfp4 mma f16x n{n} k{k} b{b}: {:.1} us/call, {:.0} GB/s of weights", r.us_per_call, r.weight_gbps);
    Ok(true)
}
