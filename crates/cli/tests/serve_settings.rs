// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD

use std::process::{Command, Output};

fn serve() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_astral"));
    cmd.env_clear().env("CUDA_VISIBLE_DEVICES", "").arg("serve");
    cmd
}

fn serve_dummy() -> Command {
    let mut cmd = serve();
    cmd.args(["model.gguf", "--checkpoint", "nonexistent-ckpt"]);
    cmd
}

fn stderr(o: &Output) -> String {
    String::from_utf8(o.stderr.clone()).expect("stderr is utf-8")
}

#[test]
fn rejects_unknown_setting_with_typo_suggestion_before_model_loading() {
    // Build the unknown name dynamically so the workspace SETTINGS table test does not treat it as a read variable.
    let unknown = ["ASTRAL", "KV88"].join("_");
    let o = serve_dummy().env(&unknown, "1").output().unwrap();
    let err = stderr(&o);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(o.stdout.is_empty());
    assert!(err.contains(&unknown), "{err}");
    assert!(err.contains("did you mean ASTRAL_KV8?"), "{err}");
    assert!(!err.contains("tokenizer.json"), "should fail before model loading: {err}");
    assert!(!err.contains("astral: no preset"), "should not print startup summary on error: {err}");
}

#[test]
fn rejects_zero_and_empty_values_on_set_flags_before_model_loading() {
    for var in ["ASTRAL_KV8", "ASTRAL_NO_GRAPH"] {
        for bad in ["0", ""] {
            let o = serve_dummy().env(var, bad).output().unwrap();
            let err = stderr(&o);
            assert_eq!(o.status.code(), Some(1), "{var}={bad:?}: {err}");
            assert!(o.stdout.is_empty());
            assert!(err.contains(var), "{var}={bad:?}: {err}");
            assert!(err.contains("any value turns it on, 0 too: leave it out"), "{var}={bad:?}: {err}");
            assert!(!err.contains("tokenizer.json"), "{var}={bad:?} should fail before model loading: {err}");
        }
    }
}

#[test]
fn logs_validated_settings_summary_and_proceeds_to_startup() {
    let o = serve_dummy().output().unwrap();
    let err = stderr(&o);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(o.stdout.is_empty());
    assert!(err.contains("astral: no preset, 0 settings from the environment\n"), "{err}");
    assert!(err.contains("tokenizer.json"), "expected startup to proceed to tokenizer loading: {err}");

    let o = serve_dummy().env("ASTRAL_KV8", "1").env("ASTRAL_NO_GRAPH", "1").output().unwrap();
    let err = stderr(&o);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(o.stdout.is_empty());
    assert!(err.contains("astral: no preset, 2 settings from the environment\n"), "{err}");
    assert!(err.contains("tokenizer.json"), "expected startup to proceed to tokenizer loading: {err}");
}

#[test]
fn usage_errors_still_precede_settings_validation() {
    let o = serve().args(["model.gguf", "--checkpoint", "nonexistent-ckpt", "--bogus"]).env("ASTRAL_KV8", "0").output().unwrap();
    let err = stderr(&o);
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(o.stdout.is_empty());
    assert!(err.contains("unknown option --bogus"), "{err}");
    assert!(err.contains("astral serve --help"), "{err}");
}
