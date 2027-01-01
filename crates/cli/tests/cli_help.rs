// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD

use std::process::{Command, Output};

fn run_astral(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_astral")).args(args).output().expect("failed to spawn astral binary")
}

fn stdout(o: &Output) -> String {
    String::from_utf8(o.stdout.clone()).expect("stdout is utf-8")
}

fn stderr(o: &Output) -> String {
    String::from_utf8(o.stderr.clone()).expect("stderr is utf-8")
}

#[test]
fn root_help_flags_and_subcommand_exit_zero_and_show_core_commands() {
    for args in [&["--help"][..], &["-h"][..], &["help"][..], &["help", "--help"][..]] {
        let out = run_astral(args);
        assert_eq!(out.status.code(), Some(0), "args={args:?}, stderr={}", stderr(&out));
        assert!(stderr(&out).is_empty(), "args={args:?} should not write to stderr");
        let text = stdout(&out);
        let line_count = text.lines().count();
        assert!(line_count < 25, "args={args:?} produced {line_count} lines (limit <25):\n{text}");
        for core in ["serve", "serve-qwen4", "hw", "selftest", "version"] {
            assert!(text.contains(core), "args={args:?} missing core command {core}");
        }
        assert!(text.contains("astral help --all"), "args={args:?} missing 'astral help --all' hint");
        for dev in ["qwen4-gpu", "kbench", "t45-diff", "cmp-prefill"] {
            assert!(!text.contains(dev), "args={args:?} leaked dev command {dev}");
        }
    }
}

#[test]
fn help_all_lists_all_33_commands_and_kbench_modes() {
    let out = run_astral(&["help", "--all"]);
    assert_eq!(out.status.code(), Some(0), "stderr={}", stderr(&out));
    assert!(stderr(&out).is_empty());
    let text = stdout(&out);

    let all_33 = [
        "serve",
        "serve-qwen4",
        "build-draft-vocab",
        "hw",
        "selftest",
        "version",
        "gguf-info",
        "generate",
        "qwen-generate",
        "spec-generate",
        "score",
        "xm-score",
        "qwen4-inspect",
        "qwen4-ref",
        "qwen4-gpu",
        "qwen4-draft-ab",
        "qwen4-loop-ref",
        "qwen4-txn",
        "qwen4-prof",
        "qwen4-spec",
        "qwen4-turns",
        "qwen4-mtp",
        "qwen4-mtp-ref",
        "verify-embd",
        "verify-model",
        "dump-logits",
        "dump-final-logits",
        "dump-verify-logits",
        "trace",
        "cmp-prefill",
        "ls-diag",
        "t45-diff",
        "prefix-check",
        "settings",
        "kbench",
    ];
    for cmd in all_33 {
        assert!(text.contains(cmd), "help --all missing command '{cmd}'");
    }
    for mode in ["mxfp4-gemv", "mxfp4-mma", "mxfp4-mma-f16", "nvfp4-items", "bf16-shared"] {
        assert!(text.contains(mode), "help --all missing kbench mode '{mode}'");
    }
    for group in ["Serving:", "Diagnostics:", "Qwen4 research:", "Verification:", "Kernel benchmarks:"] {
        assert!(text.contains(group), "help --all missing group header '{group}'");
    }
}

#[test]
fn serve_and_serve_qwen4_help_intercept_before_positional_checks() {
    for args in [&["serve", "--help"][..], &["serve", "-h"][..], &["serve", "model/", "--help"][..], &["help", "serve"][..]] {
        let out = run_astral(args);
        assert_eq!(out.status.code(), Some(0), "args={args:?}, stderr={}", stderr(&out));
        assert!(stderr(&out).is_empty());
        let text = stdout(&out);
        for flag in ["--checkpoint", "--draft", "--draft-alt", "--alt-from", "--no-draft", "--k", "--host", "--port", "--ctx", "--name", "--queue"] {
            assert!(text.contains(flag), "args={args:?} missing flag {flag}:\n{text}");
        }
    }

    for args in [&["serve-qwen4", "--help"][..], &["serve-qwen4", "-h"][..], &["serve-qwen4", "dir/", "--help"][..], &["help", "serve-qwen4"][..]] {
        let out = run_astral(args);
        assert_eq!(out.status.code(), Some(0), "args={args:?}, stderr={}", stderr(&out));
        assert!(stderr(&out).is_empty());
        let text = stdout(&out);
        for flag in ["--draft", "--no-draft", "--ctx", "--tmax", "--host", "--port", "--name", "--queue", "--loop", "--passes"] {
            assert!(text.contains(flag), "args={args:?} missing flag {flag}:\n{text}");
        }
    }
}

#[test]
fn other_core_and_dev_commands_support_help() {
    for (args, expected) in [
        (&["hw", "--help"][..], "--bench-fresh"),
        (&["build-draft-vocab", "--help"][..], "--limit"),
        (&["help", "build-draft-vocab"][..], "--input"),
        (&["hw", "-h"][..], "--bench"),
        (&["selftest", "--help"][..], "astral selftest"),
        (&["version", "-h"][..], "--version"),
        (&["help", "kbench"][..], "bf16-shared"),
        (&["kbench", "--help"][..], "mxfp4-mma-f16"),
        (&["kbench", "mxfp4-gemv", "--help"][..], "nvfp4-items"),
        (&["qwen4-gpu", "--help"][..], "--loop-fault"),
        (&["cmp-prefill", "--help"][..], "astral cmp-prefill"),
        (&["score", "--help"][..], "astral score"),
        (&["qwen-generate", "--help"][..], "astral qwen-generate"),
    ] {
        let out = run_astral(args);
        assert_eq!(out.status.code(), Some(0), "args={args:?}, stderr={}", stderr(&out));
        assert!(stderr(&out).is_empty());
        assert!(stdout(&out).contains(expected), "args={args:?} missing {expected}:\n{}", stdout(&out));
    }
}

#[test]
fn unknown_command_and_invalid_flags_exit_two_with_short_stderr_hint() {
    // Unknown command
    let out = run_astral(&["unknown-cmd"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(stdout(&out).is_empty());
    let err = stderr(&out);
    assert!(err.contains("unknown-cmd"), "stderr={err}");
    assert!(err.contains("astral --help"), "stderr={err}");
    assert!(err.lines().count() <= 4, "error should be concise, not a 33-command dump:\n{err}");

    // Missing command
    let out = run_astral(&[]);
    assert_eq!(out.status.code(), Some(2));
    assert!(stdout(&out).is_empty());
    assert!(stderr(&out).contains("astral --help"));

    // Invalid flag on serve
    let out = run_astral(&["serve", "model/", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(stdout(&out).is_empty());
    let err = stderr(&out);
    assert!(err.contains("--bogus"), "stderr={err}");
    assert!(err.contains("astral serve --help"), "stderr={err}");

    // Missing positional argument on serve
    let out = run_astral(&["serve"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(stdout(&out).is_empty());
    assert!(stderr(&out).contains("astral serve --help"));

    // Invalid flag on serve-qwen4
    let out = run_astral(&["serve-qwen4", "dir/", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(stdout(&out).is_empty());
    let err = stderr(&out);
    assert!(err.contains("unknown option --bogus"), "stderr={err}");
    assert!(err.contains("astral serve-qwen4 --help"), "stderr={err}");

    // Invalid flag on hw
    let out = run_astral(&["hw", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(stdout(&out).is_empty());
    let err = stderr(&out);
    assert!(err.contains("--bogus"), "stderr={err}");
    assert!(err.contains("astral hw --help"), "stderr={err}");

    // Unknown kbench mode
    let out = run_astral(&["kbench", "nope"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(stdout(&out).is_empty());
    let err = stderr(&out);
    assert!(err.contains("nope"), "stderr={err}");
    assert!(err.contains("astral kbench --help"), "stderr={err}");

    // Unknown command passed to `astral help`
    let out = run_astral(&["help", "no-such-cmd"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(stdout(&out).is_empty());
    assert!(stderr(&out).contains("no-such-cmd"));
}

#[test]
fn version_flags_and_subcommand_exit_zero() {
    for args in [&["version"][..], &["--version"][..], &["-V"][..]] {
        let out = run_astral(args);
        assert_eq!(out.status.code(), Some(0), "args={args:?}, stderr={}", stderr(&out));
        assert!(stdout(&out).contains("astral "));
    }
}

#[test]
fn serve_qwen4_preset_without_draft_vocab_mentions_both_recovery_options() {
    let out = Command::new(env!("CARGO_BIN_EXE_astral"))
        .args(["serve-qwen4", "/tmp/unused", "--draft", "/tmp/unused-draft", "--preset", "qwen4-rtx4090"])
        .env_clear()
        .env("ASTRAL_Q4_EXPERTS_GGUF", "/")
        .env("ASTRAL_Q4_OVERLAY", "/")
        .output()
        .expect("failed to spawn astral binary");
    assert_eq!(out.status.code(), Some(1), "stderr={}", stderr(&out));
    let err = stderr(&out);
    assert!(err.contains("astral build-draft-vocab"), "stderr={err}");
    assert!(err.contains("ASTRAL_Q4_HEAD=nvfp4"), "stderr={err}");
}

#[test]
fn build_draft_vocab_end_to_end_and_min_id_validation() {
    let base = std::env::temp_dir().join(format!("astral-draft-vocab-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let ckpt = base.join("qwen4-nvfp4");
    let tok_dir = ckpt.join("tokenizer-compat");
    std::fs::create_dir_all(&tok_dir).unwrap();

    // Minimal WordLevel tokenizer.json covering ASCII letters 'a'..'z' (IDs 0..25) + [UNK]=26.
    let mut vocab = serde_json::Map::new();
    for i in 0u8..26 {
        vocab.insert(((b'a' + i) as char).to_string(), serde_json::json!(i));
    }
    vocab.insert("[UNK]".into(), serde_json::json!(26));
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Split",
            "pattern": { "Regex": "[\\s\\S]" },
            "behavior": "Isolated",
            "invert": false
        },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "[UNK]"
        }
    });
    std::fs::write(tok_dir.join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();
    std::fs::write(ckpt.join("config.json"), r#"{"text_config":{"vocab_size":26}}"#).unwrap();

    let corpus = base.join("corpus.txt");
    let out_ids = base.join("ids.txt");
    std::fs::write(&corpus, "zzzzzaaabbbcdefghijklmnopq").unwrap();

    let out = run_astral(&["build-draft-vocab", ckpt.to_str().unwrap(), "--input", corpus.to_str().unwrap(), "--out", out_ids.to_str().unwrap(), "--limit", "18"]);
    assert_eq!(out.status.code(), Some(0), "stderr={}", stderr(&out));
    assert!(stdout(&out).contains("DRAFT_VOCAB="), "stdout={}", stdout(&out));

    let ids: Vec<u32> = std::fs::read_to_string(&out_ids).unwrap().lines().map(|l| l.parse().unwrap()).collect();
    assert_eq!(ids.len(), 18);
    assert_eq!(ids[0], 25); // 'z' (5x)
    assert_eq!(ids[1], 0); // 'a' (3x)
    assert_eq!(ids[2], 1); // 'b' (3x)

    // Fewer than 16 distinct IDs must be rejected.
    let original = std::fs::read(&out_ids).unwrap();
    let tiny = base.join("tiny.txt");
    std::fs::write(&tiny, "abcdefghijklmno").unwrap();
    let bad = run_astral(&["build-draft-vocab", ckpt.to_str().unwrap(), "--input", tiny.to_str().unwrap(), "--out", out_ids.to_str().unwrap()]);
    assert_eq!(bad.status.code(), Some(1));
    assert!(stderr(&bad).contains("at least 16"), "stderr={}", stderr(&bad));
    assert_eq!(std::fs::read(&out_ids).unwrap(), original, "invalid input must preserve the previous vocabulary");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn serve_and_serve_qwen4_fail_fast_with_exit_two_on_invalid_numeric_flags() {
    for (args, expected_hint, expected_err) in [
        (&["serve", "model_dir", "--ctx", "0"][..], "astral serve --help", "--ctx"),
        (&["serve", "--ctx=0", "model_dir"][..], "astral serve --help", "--ctx"),
        (&["serve", "model_dir", "--k", "0"][..], "astral serve --help", "--k"),
        (&["serve", "model_dir", "--k", "8"][..], "astral serve --help", "--k"),
        (&["serve", "model_dir", "--queue", "0"][..], "astral serve --help", "--queue"),
        (&["serve", "model_dir", "--alt-from", "4096"][..], "astral serve --help", "--draft-alt"),
        (&["serve", "--port=8080"][..], "astral serve --help", "missing model"),
        (&["serve", "model_dir", "extra_dir"][..], "astral serve --help", "unexpected argument"),
        (&["serve-qwen4", "qwen_dir", "--no-draft", "--queue", "0"][..], "astral serve-qwen4 --help", "--queue"),
        (&["serve-qwen4", "--no-draft", "--queue=0", "qwen_dir"][..], "astral serve-qwen4 --help", "--queue"),
        (&["serve-qwen4", "--no-draft", "--tmax=9000", "qwen_dir"][..], "astral serve-qwen4 --help", "--tmax"),
        (&["serve-qwen4", "--no-draft"][..], "astral serve-qwen4 --help", "missing checkpoint directory"),
    ] {
        let out = run_astral(args);
        assert_eq!(out.status.code(), Some(2), "args={args:?}, stdout={}, stderr={}", stdout(&out), stderr(&out));
        assert!(stdout(&out).is_empty(), "args={args:?} should not write stdout");
        let err = stderr(&out);
        assert!(err.contains(expected_err), "args={args:?} stderr missing '{expected_err}':\n{err}");
        assert!(err.contains(expected_hint), "args={args:?} stderr missing '{expected_hint}':\n{err}");
    }
}

#[test]
fn diagnostic_and_qwen4_commands_exit_two_with_help_hint_on_usage_errors() {
    for (args, expected_hint, expected_err) in [
        (&["gguf-info", "model.gguf", "--tensor"][..], "astral gguf-info --help", "unknown option --tensor"),
        (&["gguf-info", "model.gguf", "--tensors=1"][..], "astral gguf-info --help", "does not take a value"),
        (&["gguf-info", "model.gguf", "extra"][..], "astral gguf-info --help", "unexpected argument extra"),
        (&["verify-embd", "model.gguf", "log.txt", "extra"][..], "astral verify-embd --help", "unexpected argument extra"),
        (&["verify-embd", "model.gguf", "log.txt", "--verbose"][..], "astral verify-embd --help", "unknown option --verbose"),
        (&["verify-model", "model.gguf", "log.txt", "extra"][..], "astral verify-model --help", "unexpected argument extra"),
        (&["dump-logits", "m", "b", "o", "--bogus"][..], "astral dump-logits --help", "unknown option --bogus"),
        (&["xm-score", "m", "j", "o", "extra"][..], "astral xm-score --help", "unexpected argument extra"),
        (&["dump-final-logits", "m", "man", "out", "--bogus"][..], "astral dump-final-logits --help", "unknown option --bogus"),
        (&["trace", "m", "man", "out", "extra"][..], "astral trace --help", "unexpected argument extra"),
        (&["dump-verify-logits", "m", "d", "badk", "man", "out"][..], "astral dump-verify-logits --help", "k must be a number"),
        (&["settings", "--bogus"][..], "astral settings --help", "unknown option --bogus"),
        (&["settings", "qwen4-rtx4090", "extra"][..], "astral settings --help", "unexpected argument extra"),
        (&["qwen4-inspect", "dir", "--bogus"][..], "astral qwen4-inspect --help", "unknown option --bogus"),
        (&["qwen4-inspect", "dir", "--chunk=abc"][..], "astral qwen4-inspect --help", "not a number"),
        (&["qwen4-txn", "dir", "out", "--kmax=0", "1", "2"][..], "astral qwen4-txn --help", "kmax"),
        (&["qwen4-mtp", "dir", "out", "--depth=0", "1", "2"][..], "astral qwen4-mtp --help", "depth"),
        (&["qwen4-mtp-ref", "dir", "gpu", "--experts=fp8"][..], "astral qwen4-mtp-ref --help", "experts"),
        (&["qwen4-gpu", "dir", "out", "--kept-only", "1"][..], "astral qwen4-gpu --help", "--dump-layers"),
        (&["qwen4-draft-ab", "t", "d", "p", "o", "1"][..], "astral qwen4-draft-ab --help", "--first"),
        (&["qwen4-ref", "dir", "out", "--layer=1", "1"][..], "astral qwen4-ref --help", "--layer needs --input"),
        (&["qwen4-loop-ref", "dir", "ldir", "out", "--passes=0", "1"][..], "astral qwen4-loop-ref --help", "passes"),
        (&["qwen4-prof", "dir", "out", "--loop=l", "--draft=d", "1"][..], "astral qwen4-prof --help", "no --loop"),
        (&["qwen4-turns", "dir", "none", "out", "--turns=4,2", "1", "2", "3", "4"][..], "astral qwen4-turns --help", "--turns"),
        (&["qwen4-spec", "dir", "none", "out", "--depth=2", "1", "2"][..], "astral qwen4-spec --help", "mtp draft"),
    ] {
        let out = run_astral(args);
        assert_eq!(out.status.code(), Some(2), "args={args:?}, stdout={}, stderr={}", stdout(&out), stderr(&out));
        assert!(stdout(&out).is_empty(), "args={args:?} should not write stdout");
        let err = stderr(&out);
        assert!(err.contains(expected_err), "args={args:?} stderr missing '{expected_err}':\n{err}");
        assert!(err.contains(expected_hint), "args={args:?} stderr missing '{expected_hint}':\n{err}");
    }
}
