// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Qwen4-35B-A3B backend (Lab v3.0.169, milestone M0): the contracts that run without a GPU.
//!
//! [`config`] reads the release configuration into a checked [`config::Qwen4Spec`]; [`weights`]
//! checks a checkpoint's tensors against it; [`memory`] plans device and host bytes per numerics
//! profile; [`plan`] lays out the trunk visits. [`inspect`] runs all of them on a checkpoint
//! directory without reading any weight data.

pub mod config;
pub mod draft;
pub mod draft_ref;
mod draft_weights;
pub mod gdn_ref;
pub mod hostpark;
pub mod loop_ref;
pub mod memory;
pub mod model_ref;
pub mod mtp_ref;
pub mod plan;
pub mod ple_hash;
pub mod qsa_ref;
pub mod ref_weights;
pub mod reference;
pub mod session;
pub mod weights;

use astral_core::{AstralError, Result};
use astral_loader::safetensors_set::SafetensorsSet;
use serde_json::{json, Value};
use std::path::Path;

fn catalog(spec: &config::Qwen4Spec, set: &SafetensorsSet) -> std::result::Result<weights::Catalog, Vec<String>> {
    let descs: Vec<_> = set.names().filter_map(|n| set.tensor(n)).map(|t| weights::TensorDesc { name: t.name.clone(), dtype: t.dtype.clone(), shape: t.shape.clone(), bytes: t.len }).collect();
    weights::build(spec, &descs)
}

/// Spec, catalog and memory plans of the checkpoint in `dir` (`config.json` plus safetensors
/// shards), as JSON. Catalog problems are an error listing every one of them.
pub fn inspect(dir: &Path, capacities: &[u64], chunk: u64, verify_rows: u64) -> Result<Value> {
    let spec = config::Qwen4Spec::from_file(dir.join("config.json"))?;
    let set = SafetensorsSet::open(dir)?;
    let cat = catalog(&spec, &set).map_err(|e| AstralError::Invalid(format!("qwen4 catalog: {} problem(s):\n{}", e.len(), e.join("\n"))))?;
    let groups: serde_json::Map<String, Value> =
        cat.groups.iter().map(|(g, b)| (g.name().to_string(), json!({"bytes": b.bytes, "tensors": b.tensors, "gib": b.bytes as f64 / (1u64 << 30) as f64}))).collect();
    let mut plans = Vec::new();
    for &cap in capacities {
        for p in memory::Profile::ALL {
            plans.push(memory::plan(&spec, &cat, p, cap, chunk, verify_rows, memory::RTX4090_BYTES).to_json());
        }
    }
    let exec = plan::ExecutionPlan::trunk(&spec, None).map_err(AstralError::Invalid)?;
    let ple = ple_constants(&spec, &set, cat.ple_rows_per_part)?;
    Ok(json!({
        "dir": dir.display().to_string(),
        "tensors": set.len(),
        "shards": set.shard_names().count(),
        "spec": {
            "hidden": spec.hidden, "layers": spec.n_layers(), "gdn_layers": spec.count(config::LayerKind::Gdn), "qsa_layers": spec.count(config::LayerKind::Qsa),
            "vocab": spec.vocab, "experts": spec.moe.experts, "top_k": spec.moe.top_k, "norm_topk_prob": spec.moe.norm_topk_prob,
            "norm_topk_prob_defaulted": spec.moe.norm_topk_prob_defaulted, "gdn_output_gate": format!("{:?}", spec.gdn.output_gate),
            "gdn_state_dtype": format!("{:?}", spec.gdn.state_dtype), "qsa_rotary_dim": spec.qsa.rotary_dim, "qsa_max_visible": spec.qsa.max_visible(),
            "ple_layer": spec.ple.layer, "ple_heads": spec.ple.heads(), "ple_history_rows": spec.ple.history_rows(), "eos": spec.eos, "mtp_layers": spec.mtp_layers,
        },
        "expert_format": format!("{:?}", cat.expert_format),
        "ple_table_format": format!("{:?}", cat.ple_format),
        "ple_rows_per_part": cat.ple_rows_per_part,
        "groups": groups,
        "plan_fingerprint": format!("{:016x}", exec.fingerprint()),
        "ple_hash": ple,
        "memory_plans": plans,
    }))
}

/// The PLE hash constants stored in the checkpoint, checked on their own and against the ones
/// transformers derives from the configuration.
fn ple_constants(spec: &config::Qwen4Spec, set: &SafetensorsSet, rows_per_part: u64) -> Result<Value> {
    let p = format!("{}layers.{}.ple.ple_embedding.", weights::PREFIX, spec.ple.layer);
    let i64s = |n: &str| -> Result<Vec<i64>> {
        let name = format!("{p}{n}");
        match set.tensor(&name) {
            Some(t) if t.dtype == "I64" => Ok(set.read(&name, 4096)?.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect()),
            Some(t) => Err(AstralError::Invalid(format!("{name}: dtype {}, expected I64", t.dtype))),
            None => Err(AstralError::Invalid(format!("{name}: missing"))),
        }
    };
    let eos = *spec.eos.first().ok_or_else(|| AstralError::Invalid("config has no eos_token_id".into()))? as i64;
    let (ngram, hpn) = (spec.ple.ngram as usize, spec.ple.heads_per_ngram as usize);
    let stored =
        ple_hash::PleHash { ngram, heads_per_ngram: hpn, eos, multipliers: i64s("layer_multipliers")?, head_sizes: i64s("ngram_heads_vocab_sizes")?, head_offsets: i64s("ngram_heads_offsets")? };
    let derived = ple_hash::derive(spec.vocab as u64, ngram, hpn, 0, spec.ple.seed, spec.ple.vocab_base, eos);
    let scale_name = format!("{p}ngram_embedding.weight_scale");
    let scale = match set.tensor(&scale_name) {
        Some(t) if t.dtype == "F32" && t.len == 4 => Some(f32::from_le_bytes(set.read(&scale_name, 4)?.try_into().unwrap_or([0; 4]))),
        Some(t) => return Err(AstralError::Invalid(format!("{scale_name}: {} of {} bytes, expected one F32", t.dtype, t.len))),
        None => None,
    };
    Ok(json!({
        "multipliers": stored.multipliers, "head_sizes": stored.head_sizes, "rows": stored.rows(),
        "table_rows": rows_per_part * spec.ple.parts as u64,
        "stored_equals_derived": stored == derived,
        "problems": stored.problems(spec.vocab as u64, rows_per_part * spec.ple.parts as u64, spec.ple.vocab_divisible_by),
        "table_scale": scale,
    }))
}
