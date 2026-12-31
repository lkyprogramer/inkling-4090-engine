// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD

use serde_json::Value;
use std::process::{Command, Output};

fn astral() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_astral"));
    cmd.env_clear().env("CUDA_VISIBLE_DEVICES", "");
    cmd
}

fn ok_stdout(o: Output) -> String {
    assert!(o.status.success(), "stderr: {}", String::from_utf8_lossy(&o.stderr));
    assert!(o.stderr.is_empty(), "unexpected stderr: {}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

#[test]
fn root_help_lists_settings_under_25_lines() {
    let out = ok_stdout(astral().arg("--help").output().unwrap());
    let lines: Vec<&str> = out.lines().collect();
    assert!(lines.len() < 25, "root help must be under 25 lines, got {}:\n{out}", lines.len());
    assert!(out.contains("settings"), "root help missing settings:\n{out}");
}

#[test]
fn settings_help_lists_all_flags() {
    let out = ok_stdout(astral().args(["settings", "--help"]).output().unwrap());
    for expected in ["--all", "--presets", "--role <role>", "--filter <text>", "--json", "-h, --help"] {
        assert!(out.contains(expected), "settings --help missing {expected}:\n{out}");
    }
}

#[test]
fn default_settings_output_is_human_readable_and_operator_focused() {
    let out = ok_stdout(astral().arg("settings").output().unwrap());
    assert!(out.contains("Presets:"));
    assert!(out.contains("qwen4-rtx4090@1"));
    assert!(out.contains("qwen4-rtx4090@2"));
    assert!(out.contains("qwen4-rtx4090@3 (default)"));
    assert!(out.contains("Deploy:"));
    assert!(out.contains("Runtime:"));
    assert!(out.contains("ASTRAL_Q4_KVPOOL"));
    assert!(out.contains("ASTRAL_MAX_BODY_MIB"));
    assert!(!out.contains("\nFixed:\n"));
    assert!(!out.contains("\nDiagnose:\n"));
    for raw_debug in ["Num(", "One(", "Real(", "Fixed(", "18446744073709551615"] {
        assert!(!out.contains(raw_debug), "output leaked raw Debug token {raw_debug}:\n{out}");
    }
}

#[test]
fn filter_role_all_presets_and_json_modes_work() {
    let presets = ok_stdout(astral().args(["settings", "--presets"]).output().unwrap());
    assert!(presets.contains("qwen4-rtx4090@3 (default)"));
    assert!(!presets.contains("Deploy:"));

    let rollback = ok_stdout(astral().args(["settings", "--role", "rollback"]).output().unwrap());
    assert!(rollback.contains("Rollback:"));
    assert!(rollback.contains("ASTRAL_Q4_GRAPH"));
    assert!(!rollback.contains("Deploy:"));

    let filtered = ok_stdout(astral().args(["settings", "--filter", "cuda_archs"]).output().unwrap());
    assert!(filtered.contains("Build:"));
    assert!(filtered.contains("ASTRAL_CUDA_ARCHS"));

    let all_json: Value = serde_json::from_str(&ok_stdout(astral().args(["settings", "--all", "--json"]).output().unwrap())).unwrap();
    assert_eq!(all_json["presets"].as_array().unwrap().len(), astral_core::settings::PRESETS.len());
    assert_eq!(all_json["settings"].as_array().unwrap().len(), astral_core::settings::SETTINGS.len());

    let presets_json: Value = serde_json::from_str(&ok_stdout(astral().args(["settings", "--presets", "--json"]).output().unwrap())).unwrap();
    assert!(presets_json.get("presets").is_some());
    assert!(presets_json.get("settings").is_none());
    let default_presets: Vec<&Value> = presets_json["presets"].as_array().unwrap().iter().filter(|p| p["default"] == true).collect();
    assert_eq!(default_presets.len(), 1);
    assert_eq!(default_presets[0]["id"], "qwen4-rtx4090@3");

    let preset_json: Value = serde_json::from_str(&ok_stdout(astral().args(["settings", "qwen4-rtx4090@2", "--json"]).output().unwrap())).unwrap();
    assert_eq!(preset_json["id"], "qwen4-rtx4090@2");
    assert_eq!(preset_json["default"], false);
    assert_eq!(preset_json["values"]["ASTRAL_Q4_KVPOOL"], "5120");
}

#[test]
fn preset_text_output_remains_backward_compatible() {
    let out = ok_stdout(astral().args(["settings", "qwen4-rtx4090"]).output().unwrap());
    let lines: Vec<&str> = out.lines().collect();
    assert!(lines.contains(&"ASTRAL_Q4_KVPOOL=5840"));
    assert!(lines.contains(&"ASTRAL_Q4_IDX_K16=1"));
    assert!(lines.contains(&"# ASTRAL_Q4_EXPERTS_GGUF: from the environment"));
    assert!(lines.contains(&"# ASTRAL_Q4_OVERLAY: from the environment"));
    assert!(lines.iter().any(|l| l.starts_with("# ASTRAL_Q4_DRAFT_VOCAB: required when ASTRAL_Q4_HEAD=hybrid")));
    for l in &lines {
        let valid_assignment = l.split_once('=').is_some_and(|(name, _)| astral_core::settings::SETTINGS.iter().any(|s| s.name == name));
        assert!(valid_assignment || l.starts_with("# "), "unexpected preset line: {l}");
    }
}

#[test]
fn invalid_flags_and_extra_positionals_return_usage_exit_code_2() {
    for args in [
        &["settings", "--unknown"][..],
        &["settings", "--presets-list"],
        &["settings", "--role"],
        &["settings", "--role", "not-a-role"],
        &["settings", "--filter"],
        &["settings", "--all=1"],
        &["settings", "--presets", "--all"],
        &["settings", "qwen4-rtx4090", "extra"],
        &["settings", "qwen4-rtx4090", "--all"],
    ] {
        let o = astral().args(args).output().unwrap();
        let stderr = String::from_utf8(o.stderr).unwrap();
        assert_eq!(o.status.code(), Some(2), "args={args:?}, stderr={stderr}");
        assert!(o.stdout.is_empty(), "args={args:?}, stdout={}", String::from_utf8_lossy(&o.stdout));
        assert!(stderr.contains("astral settings --help"), "args={args:?}, stderr={stderr}");
    }
}
