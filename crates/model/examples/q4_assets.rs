// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Check Qwen4 serving assets offline. Never opens a CUDA device or reads tensor payloads.

use astral_core::settings;
use astral_model::qwen4::session::inspect_assets;
use std::error::Error;
use std::path::Path;

const USAGE: &str = "q4_assets TARGET_DIR DRAFT_DIR|- [--preset NAME[@VERSION]] [--tmax N]
Use the same ASTRAL_* environment as serve-qwen4, including ASTRAL_Q4_DRAFT_VOCAB for a hybrid head.
For qwen4-rtx4090@1 also supply ASTRAL_Q4_EXPERTS_GGUF and ASTRAL_Q4_OVERLAY.
Prints a metadata summary. A successful check does not establish loadability or asset identity.";

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let target = args.next().ok_or(USAGE)?;
    if target == "-h" || target == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let draft = args.next().ok_or(USAGE)?;
    let (mut preset, mut tmax) = (None, None);
    while let Some(key) = args.next() {
        let value = args.next().ok_or(USAGE)?;
        let value = value.to_str().ok_or(USAGE)?;
        match key.to_str() {
            Some("--preset") if preset.is_none() => preset = Some(settings::preset(value).map_err(|_| "unknown preset")?),
            Some("--tmax") if tmax.is_none() => tmax = Some(value.parse::<usize>().map_err(|_| "invalid tmax")?),
            _ => return Err(USAGE.into()),
        }
    }
    if let Some(p) = preset {
        settings::use_preset(p)?;
    }
    let tmax = tmax.unwrap_or_else(|| preset.map_or(128, |p| p.tmax));
    let mut report = inspect_assets(Path::new(&target), (draft != "-").then(|| Path::new(&draft)), tmax)?;
    report["preset"] = serde_json::json!(preset.map(ToString::to_string));
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
