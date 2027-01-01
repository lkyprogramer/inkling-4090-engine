// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Pre-device inspection of the serving trunk and optional DFlash2 draft. Only configs,
//! safetensors indexes and headers, and the requested vocabulary are read. Errors from
//! external parsers can contain paths, token IDs or arbitrary input strings: keep them local.

use super::*;
use crate::qwen4::draft::{draft_format, draft_ring};
use crate::qwen4::session::drafts::draft_plan;
use crate::qwen4::weights::{ExpertFormat, PleTableFormat};
use astral_core::settings;
use serde_json::{json, Value};

fn check_experts(s: &Qwen4Spec, format: ExpertFormat, gguf: Option<&ExpertsGgufSummary>) -> Result<()> {
    if gguf.is_some_and(|g| !g.has_base_fallback()) {
        return Ok(());
    }
    if format != ExpertFormat::Nvfp4PerExpert {
        let msg = if gguf.is_some() { "astral.qwen4.base_experts fallback requires NVFP4 checkpoint experts" } else { "the serving loader needs NVFP4 experts or an experts GGUF" };
        return Err(bad(msg.into()));
    }
    check_nvfp4_alignment(s)
}

/// Use the same preset and environment as the planned serving process. A success reports
/// structural compatibility only. It cannot attest to weights, runtime attachment or capacity.
pub fn inspect_assets(dir: &Path, draft: Option<&Path>, tmax: usize) -> Result<Value> {
    settings::check().map_err(|_| bad("invalid ASTRAL settings or missing preset files".into()))?;
    if !(1..=8192).contains(&tmax) {
        return Err(bad("tmax must be in 1..=8192".into()));
    }
    if draft.is_none() && settings::var_os("ASTRAL_Q4_LOOKUP").is_some() {
        return Err(bad("ASTRAL_Q4_LOOKUP requires a draft".into()));
    }
    let s = Qwen4Spec::from_file(dir.join("config.json")).map_err(|_| bad("missing or invalid target config.json".into()))?;
    Weights::validate_shapes(&s)?;
    let head = head_kind().map_err(|_| bad("invalid ASTRAL_Q4_HEAD".into()))?;
    let ids = draft_vocab_ids().map_err(|_| bad("unreadable or malformed ASTRAL_Q4_DRAFT_VOCAB".into()))?;
    let spec = draft.map(DraftSpec::from_dir).transpose().map_err(|_| bad("missing or invalid DFlash2 config.json".into()))?;
    check_head_selection(head, ids.as_deref(), s.vocab as usize, spec.as_ref()).map_err(|_| bad("incompatible LM head, draft or ASTRAL_Q4_DRAFT_VOCAB selection".into()))?;
    if head != HeadKind::Dense && !s.hidden.is_multiple_of(64) {
        return Err(bad("the NVFP4 and hybrid LM heads require a multiple of 64 columns".into()));
    }
    let trunk = ExecutionPlan::trunk(&s, None).map_err(bad)?;
    let (plan, draft_info) = match draft.zip(spec.as_ref()) {
        None => (trunk, Value::Null),
        Some((path, d)) => {
            if d.block > tmax {
                return Err(bad(format!("draft block {} exceeds tmax {tmax}", d.block)));
            }
            let plan = draft_plan(&s, &trunk, d)?;
            let (ring, _) = draft_ring(d, s.hidden as usize, s.vocab as usize, tmax)?;
            let format = draft_format(d)?;
            let set = SafetensorsSet::open(path).map_err(|_| bad("missing or invalid DFlash2 safetensors index or shard".into()))?;
            let w = d.weights(&set, s.hidden as usize)?;
            let info = json!({
                "architecture": "DFlash2", "layers": d.layers, "hidden": d.hidden, "vocab": d.vocab, "block": d.block,
                "tensors": set.len(), "shards": set.shard_names().count(), "source_dtype": w.fc.dtype, "requested_dense": format,
                "ring_rows": ring, "fc_shape": w.fc.shape, "codebook_shape": w.pred.shape,
                "proposal_rows": ids.as_ref().map_or(d.vocab, Vec::len),
            });
            (plan, info)
        }
    };
    let slots = plan.check(&s).map_err(bad)?;
    let taps: Vec<_> = plan
        .draft
        .iter()
        .flat_map(|d| &d.config_layer_ids)
        .zip(plan.tap_writes(s.hidden as usize))
        .map(|(&layer, w)| {
            let v = plan.visits[w.visit as usize];
            json!({
                "slot": w.slot, "config_layer": layer, "visit": w.visit, "weight_layer": v.weight_layer, "pass": plan.pass_of(w.visit as usize),
                "kind": format!("{:?}", v.kind), "state_slot": v.state_slot, "stage": "attn_input", "columns": w.cols,
            })
        })
        .collect();
    let set = SafetensorsSet::open(dir).map_err(|_| bad("missing or invalid target safetensors index or shard".into()))?;
    let lm = set.tensor("lm_head.weight").ok_or_else(|| bad("missing target LM head".into()))?;
    let embed = set.tensor(&format!("{PREFIX}embed_tokens.weight")).ok_or_else(|| bad("missing target embedding".into()))?;
    let cat = crate::qwen4::catalog(&s, &set).map_err(|e| bad(format!("target trunk catalog: {} problem(s) with tensor names, dtypes or shapes", e.len())))?;
    let gguf = match settings::var_os("ASTRAL_Q4_EXPERTS_GGUF") {
        None => None,
        Some(p) => {
            if !Path::new(&p).is_file() {
                return Err(bad("ASTRAL_Q4_EXPERTS_GGUF must be a file".into()));
            }
            let g = Gguf::open(&p).map_err(|_| bad("missing or invalid experts GGUF".into()))?;
            let validated = validate_experts_gguf_inner(&g, &s, astral_kernels::ops::IqS8Policy::from_settings()).map_err(|e| match e {
                ExpertsGgufError::Header(_) => bad("invalid experts GGUF headers or astral.qwen4.base_experts metadata".into()),
                ExpertsGgufError::Policy(err) => err,
            })?;
            Some(validated.summary)
        }
    };
    if cat.ple_format != PleTableFormat::Fp8E4m3 {
        return Err(bad("the serving loader needs an FP8 PLE table".into()));
    }
    check_experts(&s, cat.expert_format, gguf.as_ref())?;
    let overlay = settings::var_os("ASTRAL_Q4_OVERLAY").map(SafetensorsSet::open).transpose().map_err(|_| bad("missing or invalid overlay safetensors index or shard".into()))?;
    if let Some(o) = &overlay {
        for name in o.names() {
            let (base, over) = set.tensor(name).zip(o.tensor(name)).ok_or_else(|| bad("overlay tensor is missing from the target".into()))?;
            check_overlay(base, over).map_err(|_| bad("overlay tensor differs in dtype or shape".into()))?;
        }
    }
    let kind = match head {
        HeadKind::Dense => "dense",
        HeadKind::Nvfp4 => "nvfp4",
        HeadKind::Hybrid => "hybrid",
    };
    Ok(json!({
        "schema": "astral.qwen4.assets.v1", "stage": "cpu_metadata", "tmax": tmax,
        "target": {
            "tensors": set.len(), "shards": set.shard_names().count(), "layers": s.n_layers(), "hidden": s.hidden, "vocab": s.vocab,
            "embedding_shape": embed.shape, "embedding_dtype": embed.dtype,
            "base_experts": format!("{:?}", cat.expert_format), "ple_table": format!("{:?}", cat.ple_format),
            "overlay_tensors": overlay.as_ref().map(SafetensorsSet::len),
            "experts_gguf": gguf.as_ref().map(|g| json!({
                "status": "headers_checked",
                "layers": g.layers,
                "gguf_tensors": g.gguf_tensors,
                "base_fallback_tensors": g.base_fallback_tensors,
                "base_fallback_layers": g.base_fallback_layers,
                "tensor_types": g.tensor_types,
                "has_q4k": g.has_q4k,
            })),
        },
        "head": {"requested": kind, "source_dtype": lm.dtype, "shape": lm.shape, "distinct_vocab_rows": ids.as_ref().map(Vec::len)},
        "draft": draft_info,
        "plan": {
            "kind": "trunk",
            "fingerprint": format!("{:016x}", plan.fingerprint()), "visits": plan.visits.len(), "gdn": slots.gdn, "qsa": slots.qsa, "ple": slots.ple,
            "taps": taps,
        },
        "unchecked": [
            "weight contents, scales, PLE constants and asset identity", "GGUF tensor payloads and overlay consumption",
            "looped target, vision and MTP tensors, tokenizer and template", "device and runtime settings, conversion, CUDA, capacity, warm-up and actual attachment",
        ],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(base_fallback_tensors: usize, base_fallback_layers: usize) -> ExpertsGgufSummary {
        ExpertsGgufSummary { layers: 2, gguf_tensors: 6 - base_fallback_tensors, base_fallback_tensors, base_fallback_layers, tensor_types: Default::default(), has_q4k: false }
    }

    #[test]
    fn nvfp4_expert_alignment_applies_only_to_checkpoint_experts() {
        let mut s = Qwen4Spec::from_value(&crate::qwen4::config::tests::release()).unwrap();
        let nvfp4 = ExpertFormat::Nvfp4PerExpert;
        let bf16 = ExpertFormat::Bf16Fused;
        let pure_gguf = summary(0, 0);
        let hybrid_gguf = summary(1, 1);

        assert!(check_experts(&s, nvfp4, None).is_ok());
        assert!(check_experts(&s, nvfp4, Some(&hybrid_gguf)).is_ok());
        assert!(check_experts(&s, bf16, None).is_err());
        assert!(check_experts(&s, bf16, Some(&hybrid_gguf)).is_err());
        assert!(check_experts(&s, bf16, Some(&pure_gguf)).is_ok());

        s.moe.inter = 528;
        assert!(check_experts(&s, nvfp4, None).is_err());
        assert!(check_experts(&s, nvfp4, Some(&hybrid_gguf)).is_err());
        assert!(check_experts(&s, nvfp4, Some(&pure_gguf)).is_ok());
        assert!(check_experts(&s, bf16, Some(&pure_gguf)).is_ok());

        s.moe.inter = 512;
        s.hidden = 2080;
        assert!(check_experts(&s, nvfp4, None).is_err());
        assert!(check_experts(&s, nvfp4, Some(&hybrid_gguf)).is_err());
        assert!(check_experts(&s, nvfp4, Some(&pure_gguf)).is_ok());
    }
}
