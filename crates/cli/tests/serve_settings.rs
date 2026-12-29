// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD

use std::process::Command;

/// The exit code and stderr of `astral serve` on a model that does not exist.
fn serve(vars: &[(&str, &str)]) -> (Option<i32>, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_astral"));
    cmd.env_clear().env("CUDA_VISIBLE_DEVICES", "").args(["serve", "model.gguf", "--checkpoint", "nonexistent-ckpt"]);
    let o = cmd.envs(vars.iter().copied()).output().unwrap();
    (o.status.code(), String::from_utf8(o.stderr).unwrap())
}

#[test]
fn serve_checks_its_settings_before_it_loads_the_model() {
    // Put together here: the test of the settings table takes every whole name in the sources for one that is read.
    let unknown = ["ASTRAL", "KV88"].join("_");
    for (name, value, want) in [(unknown.as_str(), "1", "did you mean ASTRAL_KV8?"), ("ASTRAL_KV8", "0", "any value turns it on, 0 too: leave it out")] {
        let (code, err) = serve(&[(name, value)]);
        assert_eq!(code, Some(1), "{err}");
        assert!(err.contains(want) && !err.contains("tokenizer.json"), "{err}");
    }
    let (code, err) = serve(&[("ASTRAL_KV8", "1")]);
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("astral: no preset, 1 settings from the environment\n") && err.contains("tokenizer.json"), "{err}");
}
