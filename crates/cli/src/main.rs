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
//!   astral build-draft-vocab <dir> [--input <file>]... [--out <file>] [--limit <n>]   build a frequency-ranked draft vocabulary for Qwen4 hybrid LM head
//!
//! `<model>` is a `.gguf` file or a safetensors checkpoint directory.
//!   astral kbench <mxfp4-gemv | mxfp4-mma | mxfp4-mma-f16> <n> <k> <b> [iters]   time one kernel (for Nsight Compute)
//!   astral kbench nvfp4-items <n> <k> <x_rows> [iters] [rounds]   K25: decode expert GEMM, baseline vs one-row kernel
//!   astral kbench bf16-shared [n] [k] [slots] [rows] [iters] [rounds]   PW-04: BF16 GEMV, warp-per-row vs shared-matrix (default the LM head, 8 slots)
//!   astral settings [options] [<preset>[@version]]   inspect ASTRAL_* settings, roles, and versioned presets
//!   astral version        print version and build information

#![forbid(unsafe_code)]

mod args;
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

#[derive(Debug)]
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
        CommandId::BuildDraftVocab => {
            need_args(spec, rest, 1)?;
            cmd_build_draft_vocab(rest)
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
        CommandId::PrefixCheck => {
            need_args(spec, rest, 5)?;
            Ok(cmd_prefix_check(&rest[0], &rest[1], &rest[2], &rest[3], &rest[4..])?)
        }
        CommandId::SpecGenerate => {
            need_args(spec, rest, 5)?;
            Ok(cmd_spec_generate(&rest[0], &rest[1], &rest[2], &rest[3], &rest[4..])?)
        }
        CommandId::Settings => cmd_settings(rest),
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

    if args[1..].iter().take_while(|a| a.as_str() != "--").any(|a| help::is_help_flag(a)) {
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

#[derive(Debug, PartialEq, Eq)]
struct ParsedSettingsArgs {
    preset: Option<String>,
    all: bool,
    presets_only: bool,
    roles: Vec<settings::Role>,
    filter: Option<String>,
    json: bool,
}

fn parse_settings_args(rest: &[String]) -> std::result::Result<ParsedSettingsArgs, CliError> {
    let bad = |msg: String| usage_err("settings", format!("settings: {msg}"));
    let mut preset: Option<String> = None;
    let mut all = false;
    let mut presets_only = false;
    let mut roles: Vec<settings::Role> = Vec::new();
    let mut filter: Option<String> = None;
    let mut json = false;

    let mut p = args::ArgParser::new(rest).reject_separate_options(true);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(pos) => {
                if preset.is_some() {
                    return Err(bad(format!("unexpected argument {pos}")));
                }
                preset = Some(pos.to_string());
            }
            args::Arg::Option("--all") => {
                p.expect_no_value("--all").map_err(bad)?;
                all = true;
            }
            args::Arg::Option("--presets") => {
                p.expect_no_value("--presets").map_err(bad)?;
                presets_only = true;
            }
            args::Arg::Option("--role") => {
                let raw = p.take_value("--role").map_err(bad)?;
                let role = settings::Role::parse(raw).ok_or_else(|| {
                    let valid: Vec<&str> = settings::Role::ALL.iter().map(|r| r.slug()).collect();
                    bad(format!("unknown --role '{raw}' (expected one of: {})", valid.join(", ")))
                })?;
                if !roles.contains(&role) {
                    roles.push(role);
                }
            }
            args::Arg::Option("--filter") => {
                let raw = p.take_value("--filter").map_err(bad)?;
                if raw.is_empty() {
                    return Err(bad("--filter requires a non-empty value".into()));
                }
                filter = Some(raw.to_string());
            }
            args::Arg::Option("--json") => {
                p.expect_no_value("--json").map_err(bad)?;
                json = true;
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    if preset.is_some() && (all || presets_only || !roles.is_empty() || filter.is_some()) {
        return Err(bad("<preset> cannot be combined with --all, --presets, --role, or --filter".into()));
    }
    if presets_only && (all || !roles.is_empty() || filter.is_some()) {
        return Err(bad("--presets cannot be combined with --all, --role, or --filter".into()));
    }
    if all && !roles.is_empty() {
        return Err(bad("--all cannot be combined with --role".into()));
    }

    Ok(ParsedSettingsArgs { preset, all, presets_only, roles, filter, json })
}

fn preset_json(p: &settings::Preset) -> serde_json::Value {
    serde_json::json!({
        "id": p.to_string(),
        "name": p.name,
        "version": p.version,
        "default": settings::is_default_preset(p),
        "ctx": p.ctx,
        "tmax": p.tmax,
        "summary": p.summary,
        "given": p.given,
    })
}

fn setting_json(entry: &settings::Setting) -> serde_json::Value {
    serde_json::json!({
        "name": entry.name,
        "role": entry.role.slug(),
        "kind": entry.kind.to_string(),
        "description": entry.description,
    })
}

fn setting_matches_filter(entry: &settings::Setting, needle_lower: &str) -> bool {
    entry.name.to_ascii_lowercase().contains(needle_lower)
        || entry.description.to_ascii_lowercase().contains(needle_lower)
        || entry.role.slug().contains(needle_lower)
        || entry.kind.to_string().to_ascii_lowercase().contains(needle_lower)
}

fn write_presets_section(out: &mut String) {
    use std::fmt::Write as _;
    writeln!(out, "Presets:").unwrap();
    let labels: Vec<String> = settings::PRESETS.iter().map(|p| if settings::is_default_preset(p) { format!("{p} (default)") } else { p.to_string() }).collect();
    let label_width = labels.iter().map(String::len).max().unwrap_or(0) + 2;
    for (p, label) in settings::PRESETS.iter().zip(&labels) {
        writeln!(out, "  {label:<label_width$}--ctx {} --tmax {}  {}", p.ctx, p.tmax, p.summary).unwrap();
    }
}

fn render_settings(parsed: &ParsedSettingsArgs) -> std::result::Result<String, CliError> {
    use std::fmt::Write as _;
    let mut out = String::new();

    if let Some(which) = parsed.preset.as_deref() {
        let p = settings::preset(which)?;
        if parsed.json {
            let values: serde_json::Map<String, serde_json::Value> = p.values.iter().map(|(k, v)| ((*k).to_string(), serde_json::Value::String((*v).to_string()))).collect();
            let mut obj = preset_json(p);
            obj.as_object_mut().unwrap().insert("values".into(), serde_json::Value::Object(values));
            writeln!(out, "{}", serde_json::to_string_pretty(&obj).expect("preset json serializes")).unwrap();
            return Ok(out);
        }
        for (n, v) in p.values {
            writeln!(out, "{n}={v}").unwrap();
        }
        if p.values.contains(&("ASTRAL_Q4_HEAD", "hybrid")) {
            writeln!(out, "# ASTRAL_Q4_DRAFT_VOCAB: required when ASTRAL_Q4_HEAD=hybrid (build with `astral build-draft-vocab`, or override ASTRAL_Q4_HEAD=nvfp4)").unwrap();
        }
        for n in p.given {
            writeln!(out, "# {n}: from the environment").unwrap();
        }
        return Ok(out);
    }

    let is_default_view = !parsed.all && !parsed.presets_only && parsed.roles.is_empty() && parsed.filter.is_none();
    let include_presets = parsed.presets_only || parsed.all || is_default_view;
    let include_settings = !parsed.presets_only;

    let needle_lower = parsed.filter.as_deref().map(str::to_ascii_lowercase);
    let selected: Vec<&settings::Setting> = if include_settings {
        settings::SETTINGS
            .iter()
            .filter(|entry| {
                let role_ok = if !parsed.roles.is_empty() {
                    parsed.roles.contains(&entry.role)
                } else if parsed.all || needle_lower.is_some() {
                    true
                } else {
                    entry.role.is_operator_default()
                };
                role_ok && needle_lower.as_deref().is_none_or(|q| setting_matches_filter(entry, q))
            })
            .collect()
    } else {
        Vec::new()
    };

    if parsed.json {
        let mut root = serde_json::Map::new();
        if include_presets {
            root.insert("presets".into(), serde_json::Value::Array(settings::PRESETS.iter().map(preset_json).collect()));
        }
        if include_settings {
            root.insert("settings".into(), serde_json::Value::Array(selected.iter().copied().map(setting_json).collect()));
        }
        writeln!(out, "{}", serde_json::to_string_pretty(&serde_json::Value::Object(root)).expect("settings json serializes")).unwrap();
        return Ok(out);
    }

    if include_presets {
        write_presets_section(&mut out);
    }

    if include_settings {
        if selected.is_empty() {
            if include_presets {
                writeln!(out).unwrap();
            }
            if let Some(q) = parsed.filter.as_deref() {
                writeln!(out, "No settings matched filter '{q}'.").unwrap();
            } else {
                writeln!(out, "No settings matched.").unwrap();
            }
            return Ok(out);
        }

        let name_width = selected.iter().map(|e| e.name.len()).max().unwrap_or(0) + 2;
        let kind_strs: Vec<String> = selected.iter().map(|e| e.kind.to_string()).collect();
        let kind_width = kind_strs.iter().map(String::len).max().unwrap_or(0) + 2;

        for &role in settings::Role::ALL {
            let mut wrote_header = false;
            for (entry, kind_str) in selected.iter().zip(&kind_strs) {
                if entry.role != role {
                    continue;
                }
                if !wrote_header {
                    if !out.is_empty() {
                        writeln!(out).unwrap();
                    }
                    writeln!(out, "{role}:").unwrap();
                    wrote_header = true;
                }
                writeln!(out, "  {:<name_width$}{:<kind_width$}{}", entry.name, kind_str, entry.description).unwrap();
            }
        }

        if is_default_view {
            writeln!(out).unwrap();
            writeln!(
                out,
                "# Showing Deploy and Runtime settings ({} of {}). Use --all, --role <role>, or --filter <text> to see more, or `astral settings <preset>` for preset values.",
                selected.len(),
                settings::SETTINGS.len()
            )
            .unwrap();
        }
    }

    Ok(out)
}

fn cmd_settings(rest: &[String]) -> std::result::Result<bool, CliError> {
    let parsed = parse_settings_args(rest)?;
    print!("{}", render_settings(&parsed)?);
    Ok(true)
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
                // A model load can block before the listener exists. No requests need draining yet.
                if !shutdown.is_requested() && !shutdown.is_serving() {
                    eprintln!("astral: received {name} during startup, exiting");
                    std::process::exit(128 + sig);
                }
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

fn parse_shutdown_timeout(value: &str) -> std::result::Result<std::time::Duration, String> {
    value
        .parse::<u64>()
        .ok()
        .filter(|&secs| secs > 0)
        .map(std::time::Duration::from_secs)
        .filter(|&timeout| std::time::Instant::now().checked_add(timeout).is_some())
        .ok_or_else(|| format!("--shutdown-timeout {value} must be positive integer seconds within the supported deadline range"))
}

/// `serve <model> [--checkpoint <dir>] [--no-draft] [--k N] [--host H] [--port P] [--ctx N]
/// [--name S] [--queue N] [--shutdown-timeout N] [--cors-allow-origin O] [--allowed-host H]`: the OpenAI-compatible server. `<model>` is a `.gguf` file or a
/// safetensors checkpoint directory. The checkpoint directory provides the tokenizer and the
/// DSpark draft (used unless `--no-draft`); it defaults to `<model>` when that is a directory.
fn parse_serve_args_with(a: &[String], is_dir: impl Fn(&std::path::Path) -> bool) -> std::result::Result<(astral_api::ServerConfig, Option<std::time::Duration>), CliError> {
    const MAX_CTX: u32 = astral_model::inkling::MAX_CONTEXT_KV8;
    let bad = |m: String| usage_err("serve", format!("serve: {m}"));
    let mut model = None::<String>;
    let mut draft_dir = None::<String>;
    let (mut alt_dir, mut alt_from) = (None::<String>, None::<usize>);
    let (mut ckpt, mut draft, mut k, mut host, mut port, mut ctx, mut name, mut queue) =
        (None::<String>, true, 6usize, "127.0.0.1".to_string(), 8000u16, 8192u32, "inkling-2-mini".to_string(), 64usize);
    let mut shutdown_timeout = None::<std::time::Duration>;
    let (mut cors_allowed_origins, mut allowed_hosts) = (Vec::new(), Vec::new());

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(pos) => {
                if model.is_some() {
                    return Err(bad(format!("unexpected argument {pos}")));
                }
                model = Some(pos.to_string());
            }
            args::Arg::Option("--checkpoint") => ckpt = Some(p.take_value("--checkpoint").map_err(bad)?.to_string()),
            args::Arg::Option("--no-draft") => {
                p.expect_no_value("--no-draft").map_err(bad)?;
                draft = false;
            }
            args::Arg::Option("--draft") => draft_dir = Some(p.take_value("--draft").map_err(bad)?.to_string()),
            args::Arg::Option("--draft-alt") => alt_dir = Some(p.take_value("--draft-alt").map_err(bad)?.to_string()),
            args::Arg::Option("--alt-from") => {
                let v = p.take_value("--alt-from").map_err(bad)?;
                let parsed: usize = v.parse().map_err(|_| bad(format!("--alt-from must be a number (>= 1), got '{v}'")))?;
                if parsed == 0 {
                    return Err(bad("--alt-from must be >= 1".into()));
                }
                alt_from = Some(parsed);
            }
            args::Arg::Option("--k") => {
                let v = p.take_value("--k").map_err(bad)?;
                k = v.parse().map_err(|_| bad(format!("--k must be a number in 1..=7, got '{v}'")))?;
            }
            args::Arg::Option("--host") => host = p.take_value("--host").map_err(bad)?.to_string(),
            args::Arg::Option("--port") => {
                let v = p.take_value("--port").map_err(bad)?;
                port = v.parse().map_err(|_| bad(format!("--port must be a number (0..=65535), got '{v}'")))?;
            }
            args::Arg::Option("--ctx") => {
                let v = p.take_value("--ctx").map_err(bad)?;
                let parsed: u32 = v.parse().map_err(|_| bad(format!("--ctx must be a number in 1..={MAX_CTX}, got '{v}'")))?;
                if parsed == 0 || parsed > MAX_CTX {
                    return Err(bad(format!("--ctx {parsed} must be in 1..={MAX_CTX}")));
                }
                ctx = parsed;
            }
            args::Arg::Option("--name") => name = p.take_value("--name").map_err(bad)?.to_string(),
            args::Arg::Option("--queue") => {
                let v = p.take_value("--queue").map_err(bad)?;
                let parsed: usize = v.parse().map_err(|_| bad(format!("--queue must be a number (>= 1), got '{v}'")))?;
                if parsed == 0 {
                    return Err(bad("--queue must be >= 1".into()));
                }
                queue = parsed;
            }
            args::Arg::Option("--shutdown-timeout") => shutdown_timeout = Some(p.take_value("--shutdown-timeout").and_then(parse_shutdown_timeout).map_err(bad)?),
            args::Arg::Option("--cors-allow-origin") => cors_allowed_origins.push(p.take_value("--cors-allow-origin").map_err(bad)?.to_string()),
            args::Arg::Option("--allowed-host") => allowed_hosts.push(p.take_value("--allowed-host").map_err(bad)?.to_string()),
            args::Arg::Option("--dflash2") => return Err(bad("unknown option --dflash2; use --draft <dir> (auto-detects DFlash2 checkpoints)".into())),
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let gguf = model.ok_or_else(|| bad("missing model (a .gguf file or a checkpoint directory)".into()))?;
    if draft && !(1..=7).contains(&k) {
        return Err(bad(format!("--k {k} must be in 1..=7")));
    }
    if alt_from.is_some() && alt_dir.is_none() {
        return Err(bad("--alt-from requires --draft-alt".into()));
    }
    let ckpt = ckpt.or_else(|| is_dir(std::path::Path::new(&gguf)).then(|| gguf.clone()));
    let ckpt = std::path::PathBuf::from(ckpt.ok_or_else(|| bad("--checkpoint <dir> (tokenizer and draft) is required with a .gguf model".into()))?);
    let engine = astral_api::engine::EngineConfig {
        gguf: gguf.into(),
        draft: draft.then(|| draft_dir.map_or_else(|| ckpt.clone(), std::path::PathBuf::from)),
        draft_alt: alt_dir.map(|d| (std::path::PathBuf::from(d), alt_from.unwrap_or(4096))),
        k,
        ctx,
        queue,
    };
    let config = astral_api::ServerConfig { engine, tokenizer_dir: ckpt, host, port, model_name: name, cors_allowed_origins, allowed_hosts };
    Ok((config, shutdown_timeout))
}

fn parse_serve_args(a: &[String]) -> std::result::Result<(astral_api::ServerConfig, Option<std::time::Duration>), CliError> {
    parse_serve_args_with(a, |p| p.is_dir())
}

fn cmd_serve(a: &[String]) -> std::result::Result<bool, CliError> {
    let (cfg, shutdown_timeout) = parse_serve_args(a)?;
    eprintln!("astral: {}", settings::check()?);
    let shutdown_timeout = astral_api::resolve_shutdown_timeout(shutdown_timeout)?;
    let shutdown = astral_api::Shutdown::new();
    let _signals = install_shutdown_handler(shutdown.clone(), shutdown_timeout)?;
    astral_api::serve_with_shutdown(cfg, shutdown, shutdown_timeout)?;
    Ok(true)
}

enum SettingsExport {
    Print,
    File(String),
}

struct ParsedServeQwen4 {
    shutdown_timeout: Option<std::time::Duration>,
    config: astral_api::Qwen4ServerConfig,
    preset: Option<&'static settings::Preset>,
    export: Option<SettingsExport>,
}

/// Q4-15: `serve-qwen4 <dir> (--draft <dir> | --no-draft) [--ctx N] [--tmax N] [--host H] [--port P] [--name S]
/// [--queue N] [--shutdown-timeout N] [--cors-allow-origin O] [--allowed-host H] [--loop <dir> [--passes T]]`: the OpenAI-compatible server for Qwen4 (tokenizer `<dir>/tokenizer-compat/tokenizer.json`).
/// LQ-R03: `--loop` serves the looped trunk of the Looped-Qwen4 checkpoint in `<dir>` (with `--no-draft`, without ASTRAL_Q4_REUSE).
fn parse_serve_qwen4_args(a: &[String]) -> std::result::Result<ParsedServeQwen4, CliError> {
    let bad = |m: String| usage_err("serve-qwen4", format!("serve-qwen4: {m}"));
    // Detect export requests before parsing so earlier errors are redacted and an
    // option missing a value cannot consume --print-settings and start a server.
    let is_export = |raw: &str| matches!(raw.split('=').next(), Some("--print-settings" | "--settings-out"));
    let exporting = a.iter().any(|arg| is_export(arg));
    let invalid = |field: &str, detail: String| bad(if exporting { format!("invalid {field}") } else { detail });
    let mut export = None;
    let mut dir = None::<String>;
    let (mut draft, mut no_draft, mut ctx, mut tmax, mut preset) = (None::<String>, false, None::<u32>, None::<usize>, None);
    let (mut host, mut port, mut name, mut queue) = ("127.0.0.1".to_string(), 8000u16, "qwen4-35b-a3b".to_string(), 64usize);
    let mut shutdown_timeout = None::<std::time::Duration>;
    let (mut loop_dir, mut passes) = (None::<String>, None::<u32>);
    let (mut cors_allowed_origins, mut allowed_hosts) = (Vec::new(), Vec::new());

    let mut p = args::ArgParser::new(a).reject_separate_options(exporting);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(pos) if is_export(pos) => return Err(bad("settings export options must precede --".into())),
            args::Arg::Positional(pos) => {
                if dir.is_some() {
                    return Err(invalid("argument", format!("unexpected argument {pos}")));
                }
                dir = Some(pos.to_string());
            }
            args::Arg::Option("--print-settings" | "--settings-out") if export.is_some() => return Err(bad("choose only one settings export".into())),
            args::Arg::Option("--print-settings") => {
                p.expect_no_value("--print-settings").map_err(bad)?;
                export = Some(SettingsExport::Print);
            }
            args::Arg::Option("--settings-out") => {
                let path = p.take_value("--settings-out").map_err(bad)?;
                if path.is_empty() {
                    return Err(bad("--settings-out needs a file path".into()));
                }
                export = Some(SettingsExport::File(path.to_string()));
            }
            args::Arg::Option("--no-draft") => {
                p.expect_no_value("--no-draft").map_err(bad)?;
                no_draft = true;
            }
            args::Arg::Option("--draft") => draft = Some(p.take_value("--draft").map_err(bad)?.to_string()),
            args::Arg::Option("--ctx") => {
                let v = p.take_value("--ctx").map_err(bad)?;
                ctx = Some(v.parse().ok().filter(|&c: &u32| c > 0).ok_or_else(|| invalid("--ctx", format!("--ctx {v} must be >= 1")))?);
            }
            args::Arg::Option("--tmax") => {
                let v = p.take_value("--tmax").map_err(bad)?;
                tmax = Some(v.parse().ok().filter(|t| (1..=8192).contains(t)).ok_or_else(|| invalid("--tmax", format!("--tmax {v} must be in 1..=8192")))?);
            }
            args::Arg::Option("--preset") => {
                let v = p.take_value("--preset").map_err(bad)?;
                preset = Some(settings::preset(v).map_err(|e| invalid("--preset", e.to_string()))?);
            }
            args::Arg::Option("--host") => host = p.take_value("--host").map_err(bad)?.to_string(),
            args::Arg::Option("--port") => {
                let v = p.take_value("--port").map_err(bad)?;
                port = v.parse().map_err(|_| invalid("--port", format!("--port must be a number (0..=65535), got '{v}'")))?;
            }
            args::Arg::Option("--name") => name = p.take_value("--name").map_err(bad)?.to_string(),
            args::Arg::Option("--queue") => {
                let v = p.take_value("--queue").map_err(bad)?;
                queue = v.parse().ok().filter(|&q: &usize| q > 0).ok_or_else(|| invalid("--queue", format!("--queue {v} must be >= 1")))?;
            }
            args::Arg::Option("--shutdown-timeout") => {
                let v = p.take_value("--shutdown-timeout").map_err(bad)?;
                shutdown_timeout = Some(parse_shutdown_timeout(v).map_err(|e| invalid("--shutdown-timeout", e))?);
            }
            args::Arg::Option("--cors-allow-origin") => cors_allowed_origins.push(p.take_value("--cors-allow-origin").map_err(bad)?.to_string()),
            args::Arg::Option("--allowed-host") => allowed_hosts.push(p.take_value("--allowed-host").map_err(bad)?.to_string()),
            args::Arg::Option("--loop") => loop_dir = Some(p.take_value("--loop").map_err(bad)?.to_string()),
            args::Arg::Option("--passes") => {
                let v = p.take_value("--passes").map_err(bad)?;
                passes = Some(v.parse().ok().filter(|&n: &u32| n > 0).ok_or_else(|| invalid("--passes", format!("--passes {v} must be >= 1")))?);
            }
            args::Arg::Option(o) => return Err(invalid("option", p.unknown_option(o))),
        }
    }

    let dir = std::path::PathBuf::from(dir.ok_or_else(|| bad("missing checkpoint directory".into()))?);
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
    let (ctx, tmax) = (ctx.unwrap_or(preset.map_or(8192, |p| p.ctx)), tmax.unwrap_or(preset.map_or(128, |p| p.tmax)));
    let engine = astral_api::qwen4engine::Qwen4Config { dir: dir.clone(), draft: draft.map(std::path::PathBuf::from), ctx, tmax, queue, looped };
    let tokenizer = dir.join("tokenizer-compat").join("tokenizer.json");
    let config = astral_api::Qwen4ServerConfig { engine, tokenizer, host, port, model_name: name, cors_allowed_origins, allowed_hosts };
    Ok(ParsedServeQwen4 { config, preset, shutdown_timeout, export })
}

fn cmd_serve_qwen4(a: &[String]) -> std::result::Result<bool, CliError> {
    let parsed = parse_serve_qwen4_args(a)?;
    if let Some(p) = parsed.preset {
        settings::use_preset(p)?;
    }
    let shutdown_timeout = if let Some(export) = &parsed.export {
        let checked = settings::check_for_export()?;
        let timeout = astral_api::resolve_shutdown_timeout(parsed.shutdown_timeout)?;
        write_qwen4_settings(&parsed.config.engine, parsed.preset, &checked, export)?;
        if matches!(export, SettingsExport::Print) {
            return Ok(true);
        }
        eprintln!("astral: {}", checked.startup);
        timeout
    } else {
        eprintln!("astral: {}", settings::check()?);
        astral_api::resolve_shutdown_timeout(parsed.shutdown_timeout)?
    };
    let shutdown = astral_api::Shutdown::new();
    let _signals = install_shutdown_handler(shutdown.clone(), shutdown_timeout)?;
    astral_api::serve_qwen4_with_shutdown(parsed.config, shutdown, shutdown_timeout)?;
    Ok(true)
}

/// Only report what is known before the tokenizer, model, device and server are opened.
fn write_qwen4_settings(engine: &astral_api::qwen4engine::Qwen4Config, preset: Option<&settings::Preset>, checked: &settings::CheckedSettings, export: &SettingsExport) -> Result<()> {
    use astral_core::AstralError::Invalid;
    use std::io::Write;

    // Reject contradictions already known here. Asset-dependent checks stay with the loader.
    let value = |name: &str| checked.values.get(name).and_then(|v| v.as_deref());
    if engine.draft.is_none() && value("ASTRAL_Q4_LOOKUP").is_some() {
        return Err(Invalid("ASTRAL_Q4_LOOKUP requires --draft".into()));
    }
    if engine.looped.is_some() && value("ASTRAL_Q4_REUSE") == Some("1") {
        return Err(Invalid("--loop takes no ASTRAL_Q4_REUSE".into()));
    }
    if let Some(v) = value("ASTRAL_Q4_REUSE_CK")
        && !v.parse::<usize>().is_ok_and(|n| n.is_multiple_of(engine.tmax))
    {
        return Err(Invalid("ASTRAL_Q4_REUSE_CK must be a multiple of --tmax".into()));
    }
    if engine.draft.is_some()
        && value("ASTRAL_Q4_DRAFT_VOCAB").is_some()
        && matches!(value("ASTRAL_Q4_HEAD"), None | Some("dense"))
        && value("ASTRAL_Q4_DENSE_Q6") == Some("1")
        && value("ASTRAL_Q4_DENSE_LOW").is_some_and(|s| s.split(',').any(|g| g == "lm_head"))
    {
        return Err(Invalid("ASTRAL_Q4_DRAFT_VOCAB cannot gather a Q6 lm_head".into()));
    }
    let json = serde_json::json!({
        "schema": "astral.qwen4.settings.v1",
        "stage": "pre_device",
        "preset": preset.map(ToString::to_string),
        "ctx": engine.ctx,
        "tmax": engine.tmax,
        "queue": engine.queue,
        "draft": engine.draft.is_some(),
        "looped": engine.looped.is_some(),
        "passes": engine.looped.as_ref().and_then(|(_, passes)| *passes),
        "settings": checked.values,
        "startup": checked.startup,
    });
    let line = format!("{json}\n");
    match export {
        SettingsExport::Print => std::io::stdout().lock().write_all(line.as_bytes())?,
        SettingsExport::File(path) => std::fs::File::create_new(path)?.write_all(line.as_bytes())?,
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedBuildDraftVocab {
    dir: std::path::PathBuf,
    inputs: Vec<String>,
    out_path: Option<String>,
    limit: usize,
}

fn parse_build_draft_vocab_args(a: &[String]) -> std::result::Result<ParsedBuildDraftVocab, CliError> {
    use astral_api::draft_vocab::{DEFAULT_LIMIT, MIN_DISTINCT_IDS};

    let bad = |m: String| usage_err("build-draft-vocab", format!("build-draft-vocab: {m}"));
    let mut dir = None::<String>;
    let mut inputs: Vec<String> = Vec::new();
    let mut out_path: Option<String> = None;
    let mut limit = DEFAULT_LIMIT;

    let mut p = args::ArgParser::new(a);
    while let Some(arg) = p.next_arg() {
        match arg {
            args::Arg::Positional(pos) => {
                if dir.is_some() {
                    return Err(bad(format!("unexpected argument {pos}")));
                }
                dir = Some(pos.to_string());
            }
            args::Arg::Option("--input") => inputs.push(p.take_value("--input").map_err(bad)?.to_string()),
            args::Arg::Option("--out") => out_path = Some(p.take_value("--out").map_err(bad)?.to_string()),
            args::Arg::Option("--limit") => {
                let v = p.take_value("--limit").map_err(bad)?;
                limit = v.parse().ok().filter(|&n| n >= MIN_DISTINCT_IDS).ok_or_else(|| bad(format!("--limit {v} (integer >= {MIN_DISTINCT_IDS})")))?;
            }
            args::Arg::Option(o) => return Err(bad(p.unknown_option(o))),
        }
    }

    let dir = std::path::PathBuf::from(dir.ok_or_else(|| bad("missing checkpoint directory".into()))?);
    Ok(ParsedBuildDraftVocab { dir, inputs, out_path, limit })
}

/// `build-draft-vocab <dir> [--input <file>]... [--out <file>] [--limit <n>]`: tokenize UTF-8 corpus
/// text with `<dir>/tokenizer-compat/tokenizer.json` and write up to `--limit` (default 65536)
/// distinct valid token IDs in descending frequency order for `ASTRAL_Q4_DRAFT_VOCAB`.
fn cmd_build_draft_vocab(a: &[String]) -> std::result::Result<bool, CliError> {
    use astral_api::draft_vocab::DraftVocabBuilder;
    use std::io::{BufReader, BufWriter, IsTerminal};

    let parsed = parse_build_draft_vocab_args(a)?;
    if parsed.inputs.is_empty() && std::io::stdin().is_terminal() {
        return Err(usage_err("build-draft-vocab", "build-draft-vocab: no --input, and stdin is a terminal: give --input <file>, pipe the text in, or pass --input - to type it"));
    }

    let mut builder = DraftVocabBuilder::from_checkpoint(&parsed.dir)?;
    if parsed.inputs.is_empty() {
        let stdin = std::io::stdin();
        builder.feed_reader(stdin.lock())?;
    } else {
        for path in &parsed.inputs {
            if path == "-" {
                let stdin = std::io::stdin();
                builder.feed_reader(stdin.lock())?;
            } else {
                let f = std::fs::File::open(path).map_err(|e| astral_core::AstralError::Invalid(format!("open input {path}: {e}")))?;
                builder.feed_reader(BufReader::new(f))?;
            }
        }
    }

    match parsed.out_path.as_deref() {
        None | Some("-") => {
            let stdout = std::io::stdout();
            let stats = builder.write_to(parsed.limit, BufWriter::new(stdout.lock()))?;
            eprintln!("astral: wrote {} distinct token IDs (from {} tokens, {} distinct, vocab {})", stats.written_ids, stats.total_tokens, stats.distinct_tokens, stats.vocab_size);
        }
        Some(path) => {
            let mut bytes = Vec::new();
            let stats = builder.write_to(parsed.limit, &mut bytes)?;
            std::fs::write(path, bytes).map_err(|e| astral_core::AstralError::Invalid(format!("write output {path}: {e}")))?;
            let models_dir = parsed.dir.parent().filter(|p| !p.as_os_str().is_empty()).map_or_else(|| "/path/to/models".to_string(), |p| p.display().to_string());
            println!("wrote {} distinct token IDs (from {} tokens, {} distinct, vocab {}) to {path}", stats.written_ids, stats.total_tokens, stats.distinct_tokens, stats.vocab_size);
            println!("Launch with hybrid head:\n  MODELS={models_dir} DRAFT_VOCAB={path} ./examples/qwen4_rtx4090_serve.sh");
        }
    }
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
mod tests {
    use super::*;
    use std::path::PathBuf;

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
    fn both_servers_accept_shutdown_timeout_before_or_after_model() {
        let (_, timeout) = parse_serve_args_with(&strs(&["--shutdown-timeout=7", "model_dir"]), |_| true).unwrap();
        let qwen = parse_serve_qwen4_args(&strs(&["qwen_dir", "--no-draft", "--shutdown-timeout", "7"])).unwrap();
        assert_eq!(timeout, Some(std::time::Duration::from_secs(7)));
        assert_eq!(qwen.shutdown_timeout, timeout);
    }

    #[test]
    fn serve_reordered_equals_matches_positional_first() {
        let a = parse_serve_args_with(&strs(&["--port=8080", "--ctx=4096", "model_dir"]), |_| true).unwrap();
        let b = parse_serve_args_with(&strs(&["model_dir", "--port", "8080", "--ctx", "4096"]), |_| true).unwrap();
        assert_eq!(a, b);
        let (a, _) = a;
        assert_eq!(a.port, 8080);
        assert_eq!(a.engine.ctx, 4096);
        assert_eq!(a.engine.gguf, PathBuf::from("model_dir"));
        assert_eq!(a.tokenizer_dir, PathBuf::from("model_dir"));
        assert_eq!(a.engine.draft, Some(PathBuf::from("model_dir")));
    }

    #[test]
    fn serve_supports_repeatable_flags_alt_draft_and_double_dash() {
        let (cfg, _) = parse_serve_args_with(
            &strs(&[
                "--checkpoint=ckpt_dir",
                "--draft=draft_dir",
                "--draft-alt=alt_dir",
                "--alt-from=8192",
                "--k=7",
                "--port=0",
                "--queue=16",
                "--cors-allow-origin=https://a.test",
                "--cors-allow-origin",
                "https://b.test",
                "--allowed-host=api.internal",
                "--allowed-host",
                "proxy.internal",
                "--",
                "--weird-model.gguf",
            ]),
            |_| false,
        )
        .unwrap();
        assert_eq!(cfg.engine.gguf, PathBuf::from("--weird-model.gguf"));
        assert_eq!(cfg.tokenizer_dir, PathBuf::from("ckpt_dir"));
        assert_eq!(cfg.engine.draft, Some(PathBuf::from("draft_dir")));
        assert_eq!(cfg.engine.draft_alt, Some((PathBuf::from("alt_dir"), 8192)));
        assert_eq!(cfg.engine.k, 7);
        assert_eq!(cfg.port, 0);
        assert_eq!(cfg.engine.queue, 16);
        assert_eq!(cfg.cors_allowed_origins, vec!["https://a.test", "https://b.test"]);
        assert_eq!(cfg.allowed_hosts, vec!["api.internal", "proxy.internal"]);
    }

    #[test]
    fn serve_rejects_invalid_ranges_and_flag_combinations() {
        let over_ctx = (astral_model::inkling::MAX_CONTEXT_KV8 + 1).to_string();
        for (argv, needle) in [
            (vec!["model_dir", "--ctx", "0"], "--ctx"),
            (vec!["model_dir", "--ctx", over_ctx.as_str()], "--ctx"),
            (vec!["model_dir", "--k", "0"], "--k"),
            (vec!["model_dir", "--k", "8"], "--k"),
            (vec!["model_dir", "--queue", "0"], "--queue"),
            (vec!["model_dir", "--alt-from", "4096"], "--draft-alt"),
            (vec!["model_dir", "--draft-alt", "alt", "--alt-from", "0"], "--alt-from"),
            (vec!["--port=8080"], "missing model"),
            (vec!["model_dir", "extra_model"], "unexpected argument"),
            (vec!["model_dir", "--port"], "needs a value"),
            (vec!["model_dir", "--no-draft=1"], "does not take a value"),
            (vec!["model_dir", "--dflash2", "df2_dir"], "--draft <dir>"),
            (vec!["model_dir", "--dflash2=df2_dir"], "--draft <dir>"),
            (vec!["model_dir", "--bogus"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_serve_args_with(&strs(&argv), |_| true));
            assert_eq!(cmd, "serve", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }

        // --no-draft skips --k range enforcement since draft is disabled.
        let (cfg, _) = parse_serve_args_with(&strs(&["model_dir", "--no-draft", "--k", "0"]), |_| true).unwrap();
        assert_eq!(cfg.engine.draft, None);
    }

    #[test]
    fn serve_qwen4_reordered_equals_matches_positional_first() {
        let a = parse_serve_qwen4_args(&strs(&["--no-draft", "--port=8081", "--queue=16", "--ctx=4096", "--tmax=256", "qwen_dir"])).unwrap();
        let b = parse_serve_qwen4_args(&strs(&["qwen_dir", "--no-draft", "--port", "8081", "--queue", "16", "--ctx", "4096", "--tmax", "256"])).unwrap();
        assert_eq!(a.config, b.config);
        assert_eq!(a.config.port, 8081);
        assert_eq!(a.config.engine.queue, 16);
        assert_eq!(a.config.engine.ctx, 4096);
        assert_eq!(a.config.engine.tmax, 256);
        assert_eq!(a.config.engine.dir, PathBuf::from("qwen_dir"));
        assert_eq!(a.config.tokenizer, PathBuf::from("qwen_dir/tokenizer-compat/tokenizer.json"));
    }

    #[test]
    fn serve_qwen4_settings_file_keeps_server_options() {
        let mut argv = strs(&["--draft=draft", "--shutdown-timeout=7", "qwen_dir", "--allowed-host=a.test", "--allowed-host=b.test", "--port=0", "--name=test"]);
        let serving = parse_serve_qwen4_args(&argv).unwrap();
        assert!(serving.export.is_none());
        argv.push("--settings-out=settings.json".into());
        let recording = parse_serve_qwen4_args(&argv).unwrap();
        assert!(matches!(recording.export, Some(SettingsExport::File(ref path)) if path == "settings.json"));
        assert_eq!(recording.config, serving.config);
        assert_eq!(recording.shutdown_timeout, serving.shutdown_timeout);
    }

    #[test]
    fn serve_qwen4_rejects_invalid_ranges_and_flag_combinations() {
        for (argv, needle) in [
            (vec!["--no-draft"], "missing checkpoint directory"),
            (vec!["qwen_dir", "extra_dir", "--no-draft"], "unexpected argument"),
            (vec!["qwen_dir"], "give one of --draft <dir> and --no-draft"),
            (vec!["qwen_dir", "--draft=d", "--no-draft"], "give one of --draft <dir> and --no-draft"),
            (vec!["qwen_dir", "--draft=d", "--loop=l"], "--loop takes --no-draft"),
            (vec!["qwen_dir", "--no-draft", "--passes=2"], "--passes needs --loop"),
            (vec!["qwen_dir", "--no-draft", "--loop=l", "--passes=0"], "--passes"),
            (vec!["qwen_dir", "--no-draft", "--ctx=0"], "--ctx"),
            (vec!["qwen_dir", "--no-draft", "--tmax=0"], "--tmax"),
            (vec!["qwen_dir", "--no-draft", "--tmax=8193"], "--tmax"),
            (vec!["qwen_dir", "--no-draft", "--queue=0"], "--queue"),
            (vec!["qwen_dir", "--no-draft", "--port"], "needs a value"),
            (vec!["qwen_dir", "--no-draft=true"], "does not take a value"),
            (vec!["qwen_dir", "--no-draft", "--bogus"], "unknown option --bogus"),
        ] {
            let (cmd, msg) = usage_msg(parse_serve_qwen4_args(&strs(&argv)));
            assert_eq!(cmd, "serve-qwen4", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }

    #[test]
    fn build_draft_vocab_reordered_equals_repeatable_and_double_dash_match_positional_first() {
        let a = parse_build_draft_vocab_args(&strs(&["--input=a.txt", "--limit=128", "qwen_dir", "--input", "b.txt", "--out=ids.txt"])).unwrap();
        let b = parse_build_draft_vocab_args(&strs(&["qwen_dir", "--input", "a.txt", "--input", "b.txt", "--out", "ids.txt", "--limit", "128"])).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.dir, PathBuf::from("qwen_dir"));
        assert_eq!(a.inputs, vec!["a.txt", "b.txt"]);
        assert_eq!(a.out_path.as_deref(), Some("ids.txt"));
        assert_eq!(a.limit, 128);

        let dashed = parse_build_draft_vocab_args(&strs(&["--input=-", "--out=out.txt", "--", "--hyphen-dir"])).unwrap();
        assert_eq!(dashed.dir, PathBuf::from("--hyphen-dir"));
        assert_eq!(dashed.inputs, vec!["-"]);
        assert_eq!(dashed.out_path.as_deref(), Some("out.txt"));
        assert_eq!(dashed.limit, astral_api::draft_vocab::DEFAULT_LIMIT);
    }

    #[test]
    fn build_draft_vocab_rejects_invalid_args_with_usage_error() {
        let below_min = (astral_api::draft_vocab::MIN_DISTINCT_IDS - 1).to_string();
        for (argv, needle) in [
            (vec![], "missing checkpoint directory"),
            (vec!["--input=corpus.txt", "--limit=64"], "missing checkpoint directory"),
            (vec!["qwen_dir", "extra_dir"], "unexpected argument"),
            (vec!["qwen_dir", "--bogus"], "unknown option --bogus"),
            (vec!["qwen_dir", "--bogus=1"], "unknown option --bogus"),
            (vec!["qwen_dir", "--input"], "needs a value"),
            (vec!["qwen_dir", "--out"], "needs a value"),
            (vec!["qwen_dir", "--limit"], "needs a value"),
            (vec!["qwen_dir", "--limit", below_min.as_str()], "--limit"),
            (vec!["qwen_dir", "--limit=0"], "--limit"),
            (vec!["qwen_dir", "--limit=abc"], "--limit"),
        ] {
            let (cmd, msg) = usage_msg(parse_build_draft_vocab_args(&strs(&argv)));
            assert_eq!(cmd, "build-draft-vocab", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }

    #[test]
    fn settings_args_parse_valid_modes_and_reject_invalid_combinations() {
        let def = parse_settings_args(&[]).unwrap();
        assert_eq!(def, ParsedSettingsArgs { preset: None, all: false, presets_only: false, roles: vec![], filter: None, json: false });

        let filtered = parse_settings_args(&strs(&["--role=rollback", "--role", "Build", "--filter", "GRAPH", "--json"])).unwrap();
        assert_eq!(filtered.roles, vec![settings::Role::Rollback, settings::Role::Build]);
        assert_eq!(filtered.filter.as_deref(), Some("GRAPH"));
        assert!(filtered.json);

        let preset_json = parse_settings_args(&strs(&["qwen4-rtx4090@2", "--json"])).unwrap();
        assert_eq!(preset_json.preset.as_deref(), Some("qwen4-rtx4090@2"));
        assert!(preset_json.json);

        for (argv, needle) in [
            (vec!["--unknown"], "unknown option --unknown"),
            (vec!["--presets-list"], "unknown option --presets-list"),
            (vec!["--all=1"], "does not take a value"),
            (vec!["--presets=1"], "does not take a value"),
            (vec!["--json=true"], "does not take a value"),
            (vec!["--role"], "needs a value"),
            (vec!["--role", "--json"], "needs a value"),
            (vec!["--role", "bogus"], "unknown --role"),
            (vec!["--filter"], "needs a value"),
            (vec!["--filter="], "non-empty"),
            (vec!["qwen4-rtx4090", "extra"], "unexpected argument extra"),
            (vec!["qwen4-rtx4090", "--all"], "cannot be combined"),
            (vec!["qwen4-rtx4090", "--presets"], "cannot be combined"),
            (vec!["qwen4-rtx4090", "--role", "deploy"], "cannot be combined"),
            (vec!["qwen4-rtx4090", "--filter", "KV"], "cannot be combined"),
            (vec!["--presets", "--all"], "cannot be combined"),
            (vec!["--presets", "--role", "deploy"], "cannot be combined"),
            (vec!["--presets", "--filter", "KV"], "cannot be combined"),
            (vec!["--all", "--role", "deploy"], "cannot be combined"),
        ] {
            let (cmd, msg) = usage_msg(parse_settings_args(&strs(&argv)));
            assert_eq!(cmd, "settings", "argv={argv:?}");
            assert!(msg.contains(needle), "argv={argv:?}, msg={msg}");
        }
    }

    #[test]
    fn settings_render_default_and_filtered_outputs_have_no_debug_tokens() {
        let out = render_settings(&parse_settings_args(&[]).unwrap()).unwrap();
        assert!(out.contains("Presets:"));
        assert!(out.contains("qwen4-rtx4090@3 (default)"));
        assert!(out.contains("Deploy:"));
        assert!(out.contains("Runtime:"));
        assert!(!out.contains("\nFixed:\n"));
        for raw_debug in ["Num(", "One(", "Real(", "Fixed(", "18446744073709551615"] {
            assert!(!out.contains(raw_debug), "default output leaked raw debug token {raw_debug}");
        }

        let all = render_settings(&parse_settings_args(&strs(&["--all"])).unwrap()).unwrap();
        for role in settings::Role::ALL {
            assert!(all.contains(&format!("\n{role}:\n")), "--all missing role {role}");
        }
        for raw_debug in ["Num(", "One(", "Real(", "Fixed(", "18446744073709551615"] {
            assert!(!all.contains(raw_debug), "--all output leaked raw debug token {raw_debug}");
        }

        let filt = render_settings(&parse_settings_args(&strs(&["--filter", "ASTRAL_Q4_GRAPH"])).unwrap()).unwrap();
        assert!(filt.contains("Rollback:"));
        assert!(filt.contains("ASTRAL_Q4_GRAPH"));
        assert!(filt.contains("integer 0..=2"));
    }
}

#[cfg(test)]
mod shutdown_tests {
    use super::*;

    #[test]
    fn serve_and_serve_qwen4_reject_invalid_shutdown_timeout() {
        let overflow = u64::MAX.to_string();
        for bad in ["0", "-1", "abc", overflow.as_str()] {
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
