// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Built-in serving profiles and CLI option resolution for `astral serve-qwen4`.
//!
//! Precedence order (highest to lowest):
//! 1. Explicit CLI flags (`--ctx`, `--tmax`, `--responses`, `--codex-catalog`, `--sched`,
//!    `--default-sampling`, `--thinking-budget`, `--clamp-max-tokens`, `--request-log`)
//! 2. Caller environment variables (`ASTRAL_*`, `CUDA_MODULE_LOADING`)
//! 3. Selected serving profile defaults (`--profile rtx4090-qwen4`)
//! 4. Engine defaults (`--ctx 8192`, `--tmax 128`, feature flags off)

use astral_core::{AstralError, Result};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// A named serving preset supplying default `--ctx`, `--tmax`, and baseline environment values.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ServingProfile {
    pub(crate) name: &'static str,
    pub(crate) ctx: u32,
    pub(crate) tmax: usize,
    pub(crate) env: &'static [(&'static str, &'static str)],
}

/// The measured RTX 4090 Qwen4-35B-A3B production baseline (`examples/qwen4_rtx4090_serve.sh`).
pub(crate) const RTX4090_QWEN4_ENV: &[(&str, &str)] = &[
    ("CUDA_MODULE_LOADING", "EAGER"),
    // Weights and numerics
    ("ASTRAL_Q4_DENSE", "q8"),
    ("ASTRAL_Q4_KV", "fp8"),
    ("ASTRAL_Q4_DENSE_LOW", "gdn,qsa,shared,ple"),
    ("ASTRAL_Q4_DENSE_Q6", "1"),
    ("ASTRAL_Q4_PF_F16S", "1"),
    ("ASTRAL_Q4_HEAD", "hybrid"),
    // Kernel selection (prefill, decode and verify)
    ("ASTRAL_P1_PREFILL", "all"),
    ("ASTRAL_Q4_DENSE_MMA", "f16"),
    ("ASTRAL_Q8_WARP_ROWS", "4"),
    ("ASTRAL_Q4_AHEAD", "16"),
    ("ASTRAL_Q4_AHEAD_V", "16"),
    ("ASTRAL_Q4_AHEAD_VMAX", "3"),
    ("ASTRAL_Q4_FAST_SMALL", "1"),
    ("ASTRAL_Q4_AHEAD_UP", "1"),
    ("ASTRAL_Q4_GRAPH", "2"),
    ("ASTRAL_Q4_ATTN_MMA", "1"),
    ("ASTRAL_Q4_HC_MMA", "1"),
    ("ASTRAL_Q4_P1_ROUTER", "1"),
    ("ASTRAL_Q4_IDX_MMA", "1"),
    ("ASTRAL_GDN_R8", "1"),
    ("ASTRAL_Q4_GEMM_L", "1"),
    ("ASTRAL_Q4_MOE_NOREP", "1"),
    ("ASTRAL_Q4_HC_FUSE", "1"),
    ("ASTRAL_Q4_BF16_L", "1"),
    ("ASTRAL_Q4_HC_IRMS", "1"),
    ("ASTRAL_Q4_PF_OVERLAP", "1"),
    ("ASTRAL_Q4_DENSE_S8", "1"),
    ("ASTRAL_Q4_IQ_S8", "1"),
    ("ASTRAL_Q4_TOPK2", "1"),
    ("ASTRAL_Q4_IQ_T128", "1"),
    ("ASTRAL_Q4_BF16_M", "1"),
    ("ASTRAL_Q4_ATTN_NS", "4"),
    ("ASTRAL_Q4_SWQ8", "1"),
    ("ASTRAL_Q4_SCRATCH_ALIAS", "1"),
    ("ASTRAL_Q4_TMAX", "4096"),
    ("ASTRAL_Q4_IQ_RAW", "1"),
    ("ASTRAL_Q4_S8_SC", "1"),
    ("ASTRAL_GDN_R8V", "1"),
    ("ASTRAL_Q4_ATTN_KV1", "1"),
    ("ASTRAL_Q4_HC_MIX2", "1"),
    ("ASTRAL_Q4_HC_LAZY", "1"),
    ("ASTRAL_Q4_IQ_W8", "1"),
    ("ASTRAL_Q4_PREQ", "1"),
    ("ASTRAL_Q4_IQ_SWQ", "1"),
    ("ASTRAL_Q4_COMB_INJ", "1"),
    ("ASTRAL_Q4_QX_SHARE", "1"),
    ("ASTRAL_Q4_MIX_Q", "1"),
    ("ASTRAL_Q4_S8_LW", "1"),
    ("ASTRAL_Q4_IDX_G", "1"),
    ("ASTRAL_Q4_TOPK3", "1"),
    ("ASTRAL_Q4_IQ_LB", "1"),
    ("ASTRAL_Q4_ATTN_VT", "3"),
    ("ASTRAL_Q4_BF16_MW", "1"),
    ("ASTRAL_GDN_R8U", "5"),
    ("ASTRAL_Q4_HC_MIX64", "1"),
    ("ASTRAL_Q4_IQ_MRX", "1"),
    ("ASTRAL_Q4_TOPK_SEG", "1"),
    ("ASTRAL_Q4_PAR", "1"),
    ("ASTRAL_Q4_IQ_DQ", "1"),
    ("ASTRAL_Q4_ROUTER_FUSE", "2"),
    ("ASTRAL_Q4_TOPK5", "1"),
    ("ASTRAL_Q4_IQ_DQ3", "1"),
    ("ASTRAL_Q4_SNAP_BATCH", "1"),
    ("ASTRAL_Q4_REC_DIRECT", "1"),
    ("ASTRAL_Q4_DENSE_TC_MIN", "2"),
    ("ASTRAL_Q4_HC_MIX_TC", "2"),
    ("ASTRAL_Q4_BF16_TC_MIN", "2"),
    ("ASTRAL_Q4_Q6MMA_PIPE", "1"),
    // Draft
    ("ASTRAL_Q4_ARENA", "1"),
    ("ASTRAL_Q4_DRAFT", "q8"),
    ("ASTRAL_Q4_DRAFT_FLOOR", "0.35"),
    ("ASTRAL_Q4_DRAFT_ATTN2", "1"),
    ("ASTRAL_Q4_LOOKUP", "8"),
    // Sessions: prefix reuse, tokenizer cache, GPU sampling, parking, shared prefix pool
    ("ASTRAL_Q4_REUSE", "1"),
    ("ASTRAL_Q4_REUSE_CK", "8192"),
    ("ASTRAL_Q4_REUSE_TAIL", "2"),
    ("ASTRAL_Q4_REUSE_END", "256"),
    ("ASTRAL_Q4_REUSE_END_IN", "1"),
    ("ASTRAL_Q4_REUSE_END_IN_MIN", "65536"),
    ("ASTRAL_Q4_DFEED_TAIL", "1"),
    ("ASTRAL_Q4_DFEED_LAST", "1"),
    ("ASTRAL_Q4_PF_NL0", "1"),
    ("ASTRAL_Q4_TOK_CACHE", "1"),
    ("ASTRAL_Q4_TOK_PAR", "1"),
    ("ASTRAL_Q4_TOK_PAR_MIN", "16384"),
    ("ASTRAL_Q4_TOK_PREFIX", "1"),
    ("ASTRAL_Q4_GPU_SAMPLE", "1"),
    ("ASTRAL_Q4_SPEC_SAMPLE", "1"),
    ("ASTRAL_Q4_SAMPLE_SEL", "1"),
    ("ASTRAL_Q4_PLE_WARM", "1"),
    ("ASTRAL_Q4_PARK", "3400"),
    ("ASTRAL_Q4_HOST_PARK", "30720"),
    ("ASTRAL_Q4_DROP_LOAD_CACHE", "1"),
    ("ASTRAL_Q4_PREFIX_POOL", "12"),
    // API
    ("ASTRAL_SCHED", "1"),
    ("ASTRAL_Q4_DEFAULT_SAMPLING", "1"),
    ("ASTRAL_Q4_THINKING_BUDGET", "16384"),
    ("ASTRAL_CLAMP_MAX_TOKENS", "1"),
    ("ASTRAL_RESPONSES", "1"),
];

pub(crate) const PROFILES: &[ServingProfile] = &[ServingProfile { name: "rtx4090-qwen4", ctx: 206_848, tmax: 4096, env: RTX4090_QWEN4_ENV }];

pub(crate) fn lookup_profile(name: &str) -> Option<&'static ServingProfile> {
    PROFILES.iter().find(|p| p.name == name)
}

/// Parsed and resolved `serve-qwen4` invocation.
#[derive(Debug, Clone)]
pub(crate) struct ServeQwen4Plan {
    pub(crate) server: astral_api::Qwen4ServerConfig,
    /// Environment variables that need to be applied (empty when caller env already matches).
    pub(crate) env_updates: Vec<(String, String)>,
    /// Concise summary of active profile and API features, printed when starting the server.
    pub(crate) summary: Option<String>,
}

/// Parses `serve-qwen4` CLI arguments and resolves profile, caller environment, and CLI flag precedence.
pub(crate) fn parse_serve_qwen4(a: &[String], caller_env: &BTreeMap<String, String>) -> Result<ServeQwen4Plan> {
    let bad = |m: String| AstralError::Invalid(format!("serve-qwen4: {m}"));
    if a.is_empty() {
        return Err(bad("missing <dir>".into()));
    }
    let dir = PathBuf::from(&a[0]);
    let (mut draft, mut no_draft) = (None::<String>, false);
    let (mut ctx_cli, mut tmax_cli) = (None::<u32>, None::<usize>);
    let (mut host, mut port, mut name, mut queue) = ("0.0.0.0".to_string(), 8000u16, "qwen4-35b-a3b".to_string(), 64usize);
    let (mut loop_dir, mut passes) = (None::<String>, None::<u32>);
    let mut profile: Option<&'static ServingProfile> = None;
    let mut cli_env_overrides: Vec<(&'static str, String)> = Vec::new();

    let mut i = 1;
    while i < a.len() {
        match a[i].as_str() {
            "--no-draft" => {
                no_draft = true;
                i += 1;
                continue;
            }
            "--responses" => {
                cli_env_overrides.push(("ASTRAL_RESPONSES", "1".into()));
                i += 1;
                continue;
            }
            "--sched" => {
                cli_env_overrides.push(("ASTRAL_SCHED", "1".into()));
                i += 1;
                continue;
            }
            "--default-sampling" => {
                cli_env_overrides.push(("ASTRAL_Q4_DEFAULT_SAMPLING", "1".into()));
                i += 1;
                continue;
            }
            "--clamp-max-tokens" => {
                cli_env_overrides.push(("ASTRAL_CLAMP_MAX_TOKENS", "1".into()));
                i += 1;
                continue;
            }
            _ => {}
        }
        let v = a.get(i + 1).ok_or_else(|| bad(format!("{} needs a value", a[i])))?;
        match a[i].as_str() {
            "--profile" => {
                profile = Some(lookup_profile(v).ok_or_else(|| {
                    let known = PROFILES.iter().map(|p| p.name).collect::<Vec<_>>().join(", ");
                    bad(format!("unknown profile {v:?} (supported: {known})"))
                })?);
            }
            "--draft" => draft = Some(v.clone()),
            "--ctx" => ctx_cli = Some(v.parse().ok().filter(|&c: &u32| c > 0).ok_or_else(|| bad(format!("ctx {v}")))?),
            "--tmax" => tmax_cli = Some(v.parse().ok().filter(|t| (1..=8192).contains(t)).ok_or_else(|| bad(format!("tmax {v} (1..=8192)")))?),
            "--host" => host = v.clone(),
            "--port" => port = v.parse().map_err(|_| bad(format!("port {v}")))?,
            "--name" => name = v.clone(),
            "--queue" => queue = v.parse().map_err(|_| bad(format!("queue {v}")))?,
            "--loop" => loop_dir = Some(v.clone()),
            "--passes" => passes = Some(v.parse().ok().filter(|&p: &u32| p > 0).ok_or_else(|| bad(format!("passes {v}")))?),
            "--codex-catalog" => cli_env_overrides.push(("ASTRAL_CODEX_CATALOG", v.clone())),
            "--thinking-budget" => {
                let n: usize = v.parse().ok().filter(|&n| n >= 1).ok_or_else(|| bad(format!("thinking-budget {v} (must be a positive integer)")))?;
                cli_env_overrides.push(("ASTRAL_Q4_THINKING_BUDGET", n.to_string()));
            }
            "--request-log" => cli_env_overrides.push(("ASTRAL_REQUEST_LOG", v.clone())),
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

    // Precedence for ctx / tmax: explicit CLI flag > profile default > engine default.
    let ctx = ctx_cli.unwrap_or_else(|| profile.map_or(8192, |p| p.ctx));
    let tmax = tmax_cli.unwrap_or_else(|| profile.map_or(128, |p| p.tmax));

    // Precedence for env vars: explicit CLI flag > caller env > profile default > engine default.
    let mut resolved: BTreeMap<String, String> = BTreeMap::new();
    if let Some(p) = profile {
        for &(k, v) in p.env {
            if !caller_env.contains_key(k) {
                resolved.insert(k.to_string(), v.to_string());
            }
        }
    }
    for (k, v) in &cli_env_overrides {
        resolved.insert((*k).to_string(), v.clone());
    }

    // Compute minimal updates needed relative to caller_env (guarantees idempotency on re-exec).
    let env_updates: Vec<(String, String)> = resolved.iter().filter(|(k, v)| caller_env.get(k.as_str()) != Some(*v)).map(|(k, v)| (k.clone(), v.clone())).collect();

    // Build effective view for concise startup summary.
    let effective = |k: &str| -> Option<&str> { resolved.get(k).map(String::as_str).or_else(|| caller_env.get(k).map(String::as_str)) };
    let mut features: Vec<String> = Vec::new();
    if let Some(p) = profile {
        features.push(format!("profile={}", p.name));
    }
    if effective("ASTRAL_RESPONSES") == Some("1") {
        features.push("responses".into());
    }
    if let Some(cat) = effective("ASTRAL_CODEX_CATALOG") {
        features.push(format!("codex-catalog={cat}"));
    }
    if effective("ASTRAL_SCHED") == Some("1") {
        features.push("sched".into());
    }
    if effective("ASTRAL_Q4_DEFAULT_SAMPLING") == Some("1") {
        features.push("default-sampling".into());
    }
    if let Some(tb) = effective("ASTRAL_Q4_THINKING_BUDGET") {
        features.push(format!("thinking-budget={tb}"));
    }
    if effective("ASTRAL_CLAMP_MAX_TOKENS") == Some("1") {
        features.push("clamp-max-tokens".into());
    }
    if let Some(log) = effective("ASTRAL_REQUEST_LOG") {
        features.push(format!("request-log={log}"));
    }
    let summary = (!features.is_empty()).then(|| format!("astral: serve-qwen4 config (ctx {ctx}, tmax {tmax}): {}", features.join(", ")));

    let looped = loop_dir.map(|d| (PathBuf::from(d), passes));
    let engine = astral_api::qwen4engine::Qwen4Config { dir: dir.clone(), draft: draft.map(PathBuf::from), ctx, tmax, queue, looped };
    let tokenizer = dir.join("tokenizer-compat").join("tokenizer.json");
    let server = astral_api::Qwen4ServerConfig { engine, tokenizer, host, port, model_name: name };
    Ok(ServeQwen4Plan { server, env_updates, summary })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| (*x).to_string()).collect()
    }

    fn apply_updates(mut env: BTreeMap<String, String>, updates: &[(String, String)]) -> BTreeMap<String, String> {
        for (k, v) in updates {
            env.insert(k.clone(), v.clone());
        }
        env
    }

    #[test]
    fn rtx4090_profile_sets_baseline_defaults_and_ctx_tmax() {
        let caller = BTreeMap::new();
        let plan = parse_serve_qwen4(&args(&["/m", "--draft", "/d", "--profile", "rtx4090-qwen4"]), &caller).unwrap();
        assert_eq!(plan.server.engine.ctx, 206_848);
        assert_eq!(plan.server.engine.tmax, 4096);
        let updated = apply_updates(caller, &plan.env_updates);
        assert_eq!(updated.get("CUDA_MODULE_LOADING").map(String::as_str), Some("EAGER"));
        assert_eq!(updated.get("ASTRAL_Q4_DENSE").map(String::as_str), Some("q8"));
        assert_eq!(updated.get("ASTRAL_Q4_KV").map(String::as_str), Some("fp8"));
        assert_eq!(updated.get("ASTRAL_Q4_REUSE").map(String::as_str), Some("1"));
        assert_eq!(updated.get("ASTRAL_Q4_REUSE_CK").map(String::as_str), Some("8192"));
        assert_eq!(updated.get("ASTRAL_Q4_PARK").map(String::as_str), Some("3400"));
        assert_eq!(updated.get("ASTRAL_Q4_HOST_PARK").map(String::as_str), Some("30720"));
        assert_eq!(updated.get("ASTRAL_Q4_PREFIX_POOL").map(String::as_str), Some("12"));
        assert_eq!(updated.get("ASTRAL_Q4_LOOKUP").map(String::as_str), Some("8"));
        assert_eq!(updated.get("ASTRAL_SCHED").map(String::as_str), Some("1"));
        assert_eq!(updated.get("ASTRAL_Q4_DEFAULT_SAMPLING").map(String::as_str), Some("1"));
        assert_eq!(updated.get("ASTRAL_Q4_THINKING_BUDGET").map(String::as_str), Some("16384"));
        assert_eq!(updated.get("ASTRAL_CLAMP_MAX_TOKENS").map(String::as_str), Some("1"));
        assert_eq!(updated.get("ASTRAL_RESPONSES").map(String::as_str), Some("1"));
        assert_eq!(plan.env_updates.len(), RTX4090_QWEN4_ENV.len());

        // Re-parsing with updated env is a no-op (idempotent for re-exec).
        let second = parse_serve_qwen4(&args(&["/m", "--draft", "/d", "--profile", "rtx4090-qwen4"]), &updated).unwrap();
        assert!(second.env_updates.is_empty());
    }

    #[test]
    fn precedence_cli_overrides_env_overrides_profile() {
        let mut caller = BTreeMap::new();
        caller.insert("ASTRAL_Q4_THINKING_BUDGET".into(), "8192".into());
        caller.insert("ASTRAL_RESPONSES".into(), "0".into());
        caller.insert("ASTRAL_REQUEST_LOG".into(), "/tmp/caller.jsonl".into());

        // Caller env wins over profile defaults (thinking budget stays 8192, responses stays 0, request log preserved).
        let plan = parse_serve_qwen4(&args(&["/m", "--draft", "/d", "--profile", "rtx4090-qwen4"]), &caller).unwrap();
        let after = apply_updates(caller.clone(), &plan.env_updates);
        assert_eq!(after.get("ASTRAL_Q4_THINKING_BUDGET").map(String::as_str), Some("8192"));
        assert_eq!(after.get("ASTRAL_RESPONSES").map(String::as_str), Some("0"));
        assert_eq!(after.get("ASTRAL_REQUEST_LOG").map(String::as_str), Some("/tmp/caller.jsonl"));
        assert_eq!(after.get("ASTRAL_SCHED").map(String::as_str), Some("1"));

        // Explicit CLI flags override both caller env and profile defaults (regardless of flag order).
        let plan2 = parse_serve_qwen4(
            &args(&[
                "/m",
                "--ctx",
                "65536",
                "--draft",
                "/d",
                "--profile",
                "rtx4090-qwen4",
                "--tmax",
                "2048",
                "--responses",
                "--thinking-budget",
                "4096",
                "--request-log",
                "/tmp/cli.jsonl",
                "--codex-catalog",
                "/tmp/cat.json",
            ]),
            &caller,
        )
        .unwrap();
        assert_eq!(plan2.server.engine.ctx, 65536);
        assert_eq!(plan2.server.engine.tmax, 2048);
        let after2 = apply_updates(caller, &plan2.env_updates);
        assert_eq!(after2.get("ASTRAL_RESPONSES").map(String::as_str), Some("1"));
        assert_eq!(after2.get("ASTRAL_Q4_THINKING_BUDGET").map(String::as_str), Some("4096"));
        assert_eq!(after2.get("ASTRAL_REQUEST_LOG").map(String::as_str), Some("/tmp/cli.jsonl"));
        assert_eq!(after2.get("ASTRAL_CODEX_CATALOG").map(String::as_str), Some("/tmp/cat.json"));

        // Re-parsing with updated env is idempotent.
        let plan2_again = parse_serve_qwen4(
            &args(&[
                "/m",
                "--ctx",
                "65536",
                "--draft",
                "/d",
                "--profile",
                "rtx4090-qwen4",
                "--tmax",
                "2048",
                "--responses",
                "--thinking-budget",
                "4096",
                "--request-log",
                "/tmp/cli.jsonl",
                "--codex-catalog",
                "/tmp/cat.json",
            ]),
            &after2,
        )
        .unwrap();
        assert!(plan2_again.env_updates.is_empty());
    }

    #[test]
    fn cli_api_flags_work_without_profile() {
        let caller = BTreeMap::new();
        let plan = parse_serve_qwen4(
            &args(&[
                "/m",
                "--no-draft",
                "--responses",
                "--codex-catalog",
                "/tmp/codex.json",
                "--sched",
                "--default-sampling",
                "--thinking-budget",
                "1024",
                "--clamp-max-tokens",
                "--request-log",
                "/tmp/req.jsonl",
            ]),
            &caller,
        )
        .unwrap();
        assert_eq!(plan.server.engine.ctx, 8192);
        assert_eq!(plan.server.engine.tmax, 128);
        let after = apply_updates(caller, &plan.env_updates);
        assert_eq!(after.get("ASTRAL_RESPONSES").map(String::as_str), Some("1"));
        assert_eq!(after.get("ASTRAL_CODEX_CATALOG").map(String::as_str), Some("/tmp/codex.json"));
        assert_eq!(after.get("ASTRAL_SCHED").map(String::as_str), Some("1"));
        assert_eq!(after.get("ASTRAL_Q4_DEFAULT_SAMPLING").map(String::as_str), Some("1"));
        assert_eq!(after.get("ASTRAL_Q4_THINKING_BUDGET").map(String::as_str), Some("1024"));
        assert_eq!(after.get("ASTRAL_CLAMP_MAX_TOKENS").map(String::as_str), Some("1"));
        assert_eq!(after.get("ASTRAL_REQUEST_LOG").map(String::as_str), Some("/tmp/req.jsonl"));
    }

    #[test]
    fn rejects_unknown_profile_and_invalid_thinking_budget() {
        let caller = BTreeMap::new();
        let err = parse_serve_qwen4(&args(&["/m", "--draft", "/d", "--profile", "nope"]), &caller).unwrap_err().to_string();
        assert!(err.contains("unknown profile"), "{err}");
        assert!(err.contains("rtx4090-qwen4"), "{err}");

        let err0 = parse_serve_qwen4(&args(&["/m", "--draft", "/d", "--thinking-budget", "0"]), &caller).unwrap_err().to_string();
        assert!(err0.contains("thinking-budget"), "{err0}");

        let err_bad = parse_serve_qwen4(&args(&["/m", "--draft", "/d", "--thinking-budget", "abc"]), &caller).unwrap_err().to_string();
        assert!(err_bad.contains("thinking-budget"), "{err_bad}");
    }
}
