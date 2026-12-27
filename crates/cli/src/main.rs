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

use astral_core::{printable, settings, Result};
use help::CommandId;
use std::process::ExitCode;

mod inkling;
mod kbench;
mod qwen4;
mod qwen4_bench;
use inkling::*;
use kbench::*;
use qwen4::*;
use qwen4_bench::*;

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
                if p.values.contains(&("ASTRAL_Q4_HEAD", "hybrid")) {
                    println!("# ASTRAL_Q4_DRAFT_VOCAB: required when ASTRAL_Q4_HEAD=hybrid");
                }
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
            // An error may quote a file: its lines stay, what steers a terminal does not.
            let text = e.to_string();
            eprintln!("error: {}", text.split('\n').map(printable).collect::<Vec<_>>().join("\n"));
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

fn cmd_gguf_info(path: &str, list_tensors: bool) -> Result<bool> {
    let g = astral_loader::open_model(path)?;
    let raw_arch = g.architecture().unwrap_or("?");
    let arch = printable(raw_arch);
    println!("file        {}", g.path.display());
    println!("gguf        v{}  alignment {}  data offset {}  file {} bytes", g.version, g.alignment, g.data_offset, g.file_len);
    println!("arch        {arch}   name {}", g.get("general.name").map(|v| printable(&v.summary())).unwrap_or_default());
    println!("tensors     {}   metadata keys {}", g.tensors.len(), g.metadata.len());
    let (gap, data) = g.coverage();
    println!("coverage    {} of {} data bytes are alignment padding", gap, data);
    println!("types:");
    for (ty, (n, bytes)) in g.type_tally() {
        println!("  {ty:<8} {n:>5} tensors  {:>9.3} GB", bytes as f64 / 1e9);
    }
    println!("{arch}.* keys:");
    for (k, v) in &g.metadata {
        if k.starts_with(&format!("{raw_arch}.")) {
            println!("  {} = {}", printable(k), printable(&v.summary()));
        }
    }
    if list_tensors {
        for t in &g.tensors {
            println!("  {:<48} {:<7} {:?}", printable(&t.name), t.ty.name(), t.dims);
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

struct SignalGuard {
    handle: signal_hook::iterator::Handle,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for SignalGuard {
    fn drop(&mut self) {
        self.handle.close();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn signal_name(sig: i32) -> &'static str {
    match sig {
        signal_hook::consts::signal::SIGINT => "SIGINT",
        signal_hook::consts::signal::SIGTERM => "SIGTERM",
        _ => "signal",
    }
}

fn install_shutdown_handler(shutdown: std::sync::Arc<astral_api::Shutdown>, timeout: std::time::Duration) -> Result<SignalGuard> {
    let mut signals = signal_hook::iterator::Signals::new([signal_hook::consts::signal::SIGINT, signal_hook::consts::signal::SIGTERM])
        .map_err(|e| astral_core::AstralError::Invalid(format!("signal handler: {e}")))?;
    let handle = signals.handle();
    let thread = std::thread::Builder::new()
        .name("astral-signal".into())
        .spawn(move || {
            for sig in signals.forever() {
                let name = signal_name(sig);
                if shutdown.trigger() {
                    eprintln!("astral: received {name}, starting graceful shutdown (timeout {}s); send again to force exit", timeout.as_secs());
                } else {
                    eprintln!("astral: received second signal ({name}), forcing immediate exit");
                    std::process::exit(128 + sig);
                }
            }
        })
        .map_err(|e| astral_core::AstralError::Invalid(format!("signal thread: {e}")))?;
    Ok(SignalGuard { handle, thread: Some(thread) })
}

/// `serve <model> [--checkpoint <dir>] [--no-draft] [--k N] [--host H] [--port P] [--ctx N]
/// [--name S] [--queue N] [--shutdown-timeout N] [--cors-allow-origin O] [--allowed-host H]`: the OpenAI-compatible server. `<model>` is a `.gguf` file or a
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
    let (mut ckpt, mut draft, mut k, mut host, mut port, mut ctx, mut name, mut queue) =
        (None::<String>, true, 6usize, "127.0.0.1".to_string(), 8000u16, 8192u32, "inkling-2-mini".to_string(), 64usize);
    let mut shutdown_timeout = None::<std::time::Duration>;
    let (mut cors_allowed_origins, mut allowed_hosts) = (Vec::new(), Vec::new());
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
            "--shutdown-timeout" => {
                let v = val(i)?;
                let secs = v.parse::<u64>().ok().filter(|&n| n >= 1).ok_or_else(|| bad(format!("serve: --shutdown-timeout {v} (positive integer seconds)")))?;
                shutdown_timeout = Some(std::time::Duration::from_secs(secs));
                i += 1;
            }
            "--cors-allow-origin" => {
                cors_allowed_origins.push(val(i)?);
                i += 1;
            }
            "--allowed-host" => {
                allowed_hosts.push(val(i)?);
                i += 1;
            }
            o => return Err(bad(format!("serve: unknown option {o}"))),
        }
        i += 1;
    }
    let ckpt = ckpt.or_else(|| std::path::Path::new(&gguf).is_dir().then(|| gguf.clone()));
    let ckpt = std::path::PathBuf::from(ckpt.ok_or_else(|| bad("serve: --checkpoint <dir> (tokenizer and draft) is required with a .gguf model".into()))?);
    let shutdown_timeout = astral_api::resolve_shutdown_timeout(shutdown_timeout)?;
    let shutdown = astral_api::Shutdown::new();
    let _signals = install_shutdown_handler(shutdown.clone(), shutdown_timeout)?;
    let engine = astral_api::engine::EngineConfig {
        gguf: gguf.into(),
        draft: draft.then(|| draft_dir.map_or_else(|| ckpt.clone(), std::path::PathBuf::from)),
        draft_alt: alt_dir.map(|d| (std::path::PathBuf::from(d), alt_from)),
        k,
        ctx,
        queue,
    };
    astral_api::serve(astral_api::ServerConfig {
        engine,
        tokenizer_dir: ckpt,
        host,
        port,
        model_name: name,
        cors_allowed_origins,
        allowed_hosts,
        shutdown: Some(shutdown),
        shutdown_timeout: Some(shutdown_timeout),
    })?;
    Ok(true)
}

/// Q4-15: `serve-qwen4 <dir> (--draft <dir> | --no-draft) [--ctx N] [--tmax N] [--host H] [--port P] [--name S]
/// [--queue N] [--shutdown-timeout N] [--cors-allow-origin O] [--allowed-host H] [--loop <dir> [--passes T]]`: the OpenAI-compatible server for Qwen4 (tokenizer `<dir>/tokenizer-compat/tokenizer.json`).
/// LQ-R03: `--loop` serves the looped trunk of the Looped-Qwen4 checkpoint in `<dir>` (with `--no-draft`, without ASTRAL_Q4_REUSE).
fn cmd_serve_qwen4(a: &[String]) -> std::result::Result<bool, CliError> {
    if a.iter().any(|arg| help::is_help_flag(arg)) {
        print!("{}", help::render_command_help(help::find_command("serve-qwen4").expect("serve-qwen4 registered")));
        return Ok(true);
    }
    let bad = |m: String| usage_err("serve-qwen4", format!("serve-qwen4: {m}"));
    let dir = std::path::PathBuf::from(a.first().ok_or_else(|| bad("missing checkpoint directory".into()))?);
    let (mut draft, mut no_draft, mut ctx, mut tmax, mut preset) = (None::<String>, false, None::<u32>, None::<usize>, None);
    let (mut host, mut port, mut name, mut queue) = ("127.0.0.1".to_string(), 8000u16, "qwen4-35b-a3b".to_string(), 64usize);
    let mut shutdown_timeout = None::<std::time::Duration>;
    let (mut loop_dir, mut passes) = (None::<String>, None::<u32>);
    let (mut cors_allowed_origins, mut allowed_hosts) = (Vec::new(), Vec::new());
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
            "--shutdown-timeout" => {
                let v = val(i)?;
                let secs = v.parse::<u64>().ok().filter(|&n| n >= 1).ok_or_else(|| bad(format!("shutdown-timeout {v} (positive integer seconds)")))?;
                shutdown_timeout = Some(std::time::Duration::from_secs(secs));
            }
            "--cors-allow-origin" => cors_allowed_origins.push(val(i)?.clone()),
            "--allowed-host" => allowed_hosts.push(val(i)?.clone()),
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
    let shutdown_timeout = astral_api::resolve_shutdown_timeout(shutdown_timeout)?;
    let shutdown = astral_api::Shutdown::new();
    let _signals = install_shutdown_handler(shutdown.clone(), shutdown_timeout)?;
    let engine = astral_api::qwen4engine::Qwen4Config { dir: dir.clone(), draft: draft.map(std::path::PathBuf::from), ctx, tmax, queue, looped };
    let tokenizer = dir.join("tokenizer-compat").join("tokenizer.json");
    astral_api::serve_qwen4(astral_api::Qwen4ServerConfig {
        engine,
        tokenizer,
        host,
        port,
        model_name: name,
        cors_allowed_origins,
        allowed_hosts,
        shutdown: Some(shutdown),
        shutdown_timeout: Some(shutdown_timeout),
    })?;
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

#[cfg(test)]
mod shutdown_tests {
    use super::*;

    #[test]
    fn serve_and_serve_qwen4_reject_invalid_shutdown_timeout() {
        for bad in ["0", "-1", "abc"] {
            let err = cmd_serve(&["model.gguf".into(), "--checkpoint".into(), "ckpt".into(), "--shutdown-timeout".into(), bad.into()]);
            assert!(matches!(err, Err(CliError::Usage { cmd: Some("serve"), .. })), "serve {bad}");

            let err = cmd_serve_qwen4(&["ckpt".into(), "--no-draft".into(), "--shutdown-timeout".into(), bad.into()]);
            assert!(matches!(err, Err(CliError::Usage { cmd: Some("serve-qwen4"), .. })), "serve-qwen4 {bad}");
        }
    }

    #[test]
    fn signal_guard_installs_and_drops_cleanly() {
        let shutdown = astral_api::Shutdown::new();
        let guard = install_shutdown_handler(shutdown, std::time::Duration::from_secs(5)).unwrap();
        drop(guard);
    }
}
