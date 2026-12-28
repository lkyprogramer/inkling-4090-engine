// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Offline Qwen4 pool preflight. Only the two configuration files are read.

use astral_model::qwen4::config::Qwen4Spec;
use astral_model::qwen4::draft_ref::DraftSpec;
use astral_model::qwen4::session::{inspect_pool, PoolInput};
use std::collections::BTreeMap;
use std::error::Error;

const USAGE: &str = "q4_pool TARGET_CONFIG_JSON DRAFT_CONFIG_JSON|- --capacity N --tmax N --page-bytes N --pool-bytes N --kv fp8|f16 --ahead N --rows MAIN[,SIDE...] [--old-rows MAIN[,SIDE...]]
Use the allocated session capacity. The first slot is the main request. For a host restore supply the old position for each slot, or zero for a cold slot.
The JSON reports simultaneous page demand. Check startup.fits separately from start.fits_pool and restore.fits_pool.";

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let target = args.next().ok_or(USAGE)?;
    if matches!(target.as_str(), "-h" | "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let draft = args.next().ok_or(USAGE)?;
    let mut flags = BTreeMap::new();
    while let Some(key) = args.next() {
        let value = args.next().ok_or_else(|| format!("missing value for {key}"))?;
        if flags.insert(key.clone(), value).is_some() {
            return Err(format!("duplicate option {key}").into());
        }
    }
    let list = |v: String| v.split(',').map(str::parse::<usize>).collect::<Result<Vec<_>, _>>();
    let old_rows = flags.remove("--old-rows").map(list).transpose()?;
    let mut take = |k: &str| flags.remove(k).ok_or_else(|| format!("missing {k}\n{USAGE}"));
    let input = PoolInput {
        capacity: take("--capacity")?.parse()?,
        tmax: take("--tmax")?.parse()?,
        page_bytes: take("--page-bytes")?.parse()?,
        pool_bytes: take("--pool-bytes")?.parse()?,
        fp8: match take("--kv")?.as_str() {
            "fp8" => true,
            "f16" => false,
            other => return Err(format!("unsupported KV format {other}; expected fp8 or f16").into()),
        },
        ahead: take("--ahead")?.parse()?,
        rows: list(take("--rows")?)?,
        old_rows,
    };
    if let Some(key) = flags.keys().next() {
        return Err(format!("unknown option {key}").into());
    }
    let spec = Qwen4Spec::from_file(target)?;
    let draft = match draft.as_str() {
        "-" => None,
        path => Some(DraftSpec::from_value(&serde_json::from_slice(&std::fs::read(path)?)?)?),
    };
    println!("{}", serde_json::to_string_pretty(&inspect_pool(&spec, draft.as_ref(), &input)?)?);
    Ok(())
}
