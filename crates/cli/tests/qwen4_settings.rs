// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD

use serde_json::Value;
use std::process::{Command, Output};

fn serve() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_astral"));
    cmd.env_clear().env("CUDA_VISIBLE_DEVICES", "").arg("serve-qwen4");
    cmd
}

fn preview() -> Command {
    let mut cmd = serve();
    cmd.args(["private-model", "--print-settings"]);
    cmd
}

fn preset() -> Command {
    let mut cmd = preview();
    // Existing files suffice here. None of them is a model or a vocabulary.
    cmd.args(["--preset", "qwen4-rtx4090", "--draft", "private-draft"])
        .env("ASTRAL_Q4_EXPERTS_GGUF", env!("CARGO_MANIFEST_DIR"))
        .env("ASTRAL_Q4_OVERLAY", "Cargo.toml")
        .env("ASTRAL_Q4_DRAFT_VOCAB", "Cargo.toml");
    cmd
}

fn json(o: &Output) -> Value {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(o.stderr.is_empty());
    let text = std::str::from_utf8(&o.stdout).unwrap();
    assert_eq!(text.lines().count(), 1);
    assert!(text.ends_with('\n'));
    assert!(!text.contains("private-") && !text.contains("Cargo.toml") && !text.contains(env!("CARGO_MANIFEST_DIR")));
    serde_json::from_slice(&o.stdout).unwrap()
}

fn rejected(o: Output, code: i32, why: &str) {
    let error = String::from_utf8(o.stderr).unwrap();
    assert_eq!(o.status.code(), Some(code), "{error}");
    assert!(o.stdout.is_empty());
    assert!(error.contains(why) && !error.contains("private-"), "{error}");
}

#[test]
fn no_device_or_model_needed_for_defaults_and_loop_options() {
    let o = preview().arg("--no-draft").output().unwrap();
    let j = json(&o);
    assert_eq!(j["schema"], "astral.qwen4.settings.v1");
    assert_eq!(j["stage"], "pre_device");
    assert_eq!(j["ctx"], 8192);
    assert_eq!(j["tmax"], 128);
    assert_eq!(j["queue"], 64);
    assert_eq!(j["draft"], false);
    assert_eq!(j["looped"], false);
    assert_eq!(j["preset"], Value::Null);
    assert_eq!(j["settings"], serde_json::json!({}));
    let j = json(&preview().args(["--no-draft", "--loop", "private-loop", "--passes", "3", "--queue", "7"]).output().unwrap());
    assert_eq!(j["looped"], true);
    assert_eq!(j["passes"], 3);
    assert_eq!(j["queue"], 7);
}

#[test]
fn preview_supports_reordered_equals_and_delimited_checkpoint_paths() {
    let o = serve()
        .args(["--print-settings", "--ctx=4096", "--queue=17", "--no-draft", "--name=--private-name", "--shutdown-timeout=7", "--", "--private-model"])
        .env("ASTRAL_SHUTDOWN_TIMEOUT_SECONDS", "30")
        .env("ASTRAL_TRUST_AUTH_CLIENT_KEY", "1")
        .output()
        .unwrap();
    let j = json(&o);
    assert_eq!(j["ctx"], 4096);
    assert_eq!(j["queue"], 17);
    assert_eq!(j["settings"]["ASTRAL_SHUTDOWN_TIMEOUT_SECONDS"], "30");
    assert_eq!(j["settings"]["ASTRAL_TRUST_AUTH_CLIENT_KEY"], "1");
}

#[test]
fn resolved_preset_cli_environment_and_explicit_removals() {
    let j = json(&preset().output().unwrap());
    assert_eq!(j["preset"], "qwen4-rtx4090@3");
    assert_eq!(j["ctx"], 206848);
    assert_eq!(j["tmax"], 4096);
    assert_eq!(j["draft"], true);
    assert_eq!(j["settings"]["ASTRAL_Q4_GRAPH"], "2");
    assert_eq!(j["settings"]["ASTRAL_Q4_DENSE_LOW"], "gdn,qsa,shared,ple");
    assert_eq!(j["settings"]["ASTRAL_Q4_DRAFT_VOCAB"], "<file>");
    let o = preset().args(["--ctx", "4096", "--tmax", "256"]).env("ASTRAL_Q4_SESSIONS", "2").env("ASTRAL_Q4_GRAPH", "").output().unwrap();
    let j = json(&o);
    assert_eq!(j["ctx"], 4096);
    assert_eq!(j["tmax"], 256);
    assert_eq!(j["settings"]["ASTRAL_Q4_SESSIONS"], "2");
    assert_eq!(j["settings"].get("ASTRAL_Q4_GRAPH"), Some(&Value::Null));
}

#[test]
fn private_paths_text_and_presence_values_do_not_change_the_bytes() {
    let run = |secret: &str| {
        preset()
            .args(["--name", secret, "--host", secret, "--allowed-host", secret, "--cors-allow-origin", secret])
            .env("ASTRAL_NO_GRAPH", secret)
            .env("ASTRAL_REQUEST_LOG", secret)
            .env("ASTRAL_Q4_TOK_TEST_TEXT", secret)
            .env("API_KEY", secret)
            .output()
            .unwrap()
    };
    let a = run("private-key-a");
    let b = run("private-key-b");
    assert_eq!(json(&a)["settings"]["ASTRAL_NO_GRAPH"], "1");
    assert_eq!(json(&b)["settings"]["ASTRAL_REQUEST_LOG"], "<redacted>");
    assert_eq!(a.stdout, b.stdout);
}

#[test]
fn malformed_export_options_cannot_fall_through_to_serving() {
    for args in [
        &["private-dir", "--no-draft", "--draft", "private-draft", "--print-settings"][..],
        &["private-dir", "--no-draft", "--passes", "2", "--print-settings"],
        &["private-dir", "--draft", "--print-settings"],
        &["--print-settings", "--no-draft"],
        &["--no-draft", "--", "--print-settings"],
        &["--no-draft", "--", "--settings-out=private-file"],
        &["private-dir", "--no-draft", "--name", "--settings-out=private-file"],
        &["private-dir", "--no-draft", "--settings-out", "--print-settings"],
        &["private-dir", "--no-draft", "--print-settings=private-flag"],
        &["private-dir", "--no-draft", "--settings-out="],
        &["private-dir", "--no-draft", "--print-settings", "--print-settings"],
        &["private-dir", "--no-draft", "--settings-out=private-file", "--settings-out=private-file"],
        &["private-dir", "--no-draft", "--settings-out", "private-file", "--print-settings"],
        &["private-dir", "--no-draft", "--print-settings", "--preset", "private-preset"],
        &["--shutdown-timeout=private-number", "--no-draft", "private-dir", "--settings-out=private-file"],
        &["private-dir", "--no-draft", "private-extra", "--print-settings"],
        &["private-dir", "--no-draft", "--print-settings", "--ctx", "private-number"],
        &["private-dir", "--no-draft", "--print-settings", "--tmax", "8193"],
    ] {
        rejected(serve().args(args).output().unwrap(), 2, "serve-qwen4");
    }
}

#[test]
fn malformed_shared_server_options_redact_private_values_during_print_settings() {
    for (args, expected) in [
        (&["private-dir", "--no-draft", "--print-settings", "--port", "private-port"][..], "invalid --port"),
        (&["private-dir", "--no-draft", "--print-settings", "--port=private-port"], "invalid --port"),
        (&["private-dir", "--no-draft", "--print-settings", "--queue", "private-queue"], "invalid --queue"),
        (&["private-dir", "--no-draft", "--print-settings", "--queue=private-queue"], "invalid --queue"),
        (&["private-dir", "--no-draft", "--print-settings", "--queue=0"], "invalid --queue"),
    ] {
        rejected(serve().args(args).output().unwrap(), 2, expected);
    }
}

#[test]
fn rejects_invalid_settings_and_known_cross_dependencies_before_export() {
    let reject = |vars: &[(&str, &str)], why: &str| rejected(preview().arg("--no-draft").envs(vars.iter().copied()).output().unwrap(), 1, why);
    reject(&[("ASTRAL_Q4_OVERLAY", "private-nonexistent")], "ASTRAL_Q4_OVERLAY");
    reject(&[("ASTRAL_SHUTDOWN_TIMEOUT_SECONDS", "private-number")], "ASTRAL_SHUTDOWN_TIMEOUT_SECONDS");
    reject(&[("ASTRAL_SHUTDOWN_TIMEOUT_SECONDS", "18446744073709551615")], "shutdown timeout");
    reject(&[("ASTRAL_Q4_HEAD", "hybrid")], "ASTRAL_Q4_DRAFT_VOCAB");
    reject(&[("ASTRAL_Q4_HC_Q8", "1"), ("ASTRAL_Q4_PF_F16S", "1")], "ASTRAL_Q4_PF_F16S");
    reject(&[("ASTRAL_Q4_LOOKUP", "8")], "ASTRAL_Q4_LOOKUP");
    reject(&[("ASTRAL_Q4_REUSE", "1"), ("ASTRAL_Q4_REUSE_CK", "63")], "--tmax");
    rejected(preview().args(["--no-draft", "--loop", "private-loop"]).env("ASTRAL_Q4_REUSE", "1").output().unwrap(), 1, "ASTRAL_Q4_REUSE");
    let o = preset().env("ASTRAL_Q4_HEAD", "dense").env("ASTRAL_Q4_DENSE_LOW", "lm_head").output().unwrap();
    rejected(o, 1, "Q6 lm_head");
}

#[test]
fn startup_creates_the_same_bytes_once_even_if_tokenizer_then_fails() {
    let dir = std::env::temp_dir().join(format!("astral-settings-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("settings.json");
    let expected = preview().arg("--no-draft").output().unwrap();
    let startup = json(&expected)["startup"].as_str().unwrap().to_owned();
    let o = serve().arg(format!("--settings-out={}", path.display())).args(["--shutdown-timeout=7", "--no-draft"]).arg(&dir).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    let error = String::from_utf8(o.stderr).unwrap();
    assert!(error.contains(&format!("astral: {startup}\n")) && error.contains("tokenizer.json"), "{error}");
    assert_eq!(std::fs::read(&path).unwrap(), expected.stdout);
    std::fs::write(&path, b"previous run").unwrap();
    let o = serve().arg(&dir).args(["--no-draft", "--settings-out"]).arg(&path).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&o.stderr).contains("tokenizer.json"));
    assert_eq!(std::fs::read(&path).unwrap(), b"previous run");
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn settings_subcommand_prints_resolved_preset_header_comment() {
    let run = |preset: &str| {
        let o = Command::new(env!("CARGO_BIN_EXE_astral")).env_clear().args(["settings", preset]).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8(o.stdout).unwrap()
    };

    let latest = run("qwen4-rtx4090");
    let mut lines = latest.lines();
    assert_eq!(lines.next(), Some("# preset qwen4-rtx4090@3 (120 values, --ctx 206848 --tmax 4096)"));
    let kv: Vec<&str> = lines.filter(|l| !l.starts_with('#')).collect();
    assert_eq!(kv.len(), 120);
    assert!(kv.iter().all(|l| l.contains('=')), "all non-comment lines must be NAME=value");

    let v1 = run("qwen4-rtx4090@1");
    assert_eq!(v1.lines().next(), Some("# preset qwen4-rtx4090@1 (114 values, --ctx 206848 --tmax 4096)"));
}
