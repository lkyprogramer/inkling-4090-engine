// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The tensor catalog of a Qwen4 checkpoint, checked against the spec.
//!
//! The expected trunk tensors (names, dtypes, shapes) are derived from [`Qwen4Spec`]; every trunk
//! tensor of the checkpoint must be one of them with exactly that dtype and shape, and every
//! expected tensor must be present. MTP (`mtp.*`) and vision (`model.visual.*`) tensors are
//! counted in their own groups and not checked. Routed experts are either ModelOpt NVFP4 per
//! expert (U8 E2M1 pairs, an E4M3 scale per 16 values, F32 `weight_scale_2` and `input_scale`) or
//! one fused BF16 tensor per projection; the format is detected from layer 0 and then required
//! for every layer. The PLE n-gram table is FP8 E4M3 with one F32 scale, or BF16.

use super::config::{LayerKind, Qwen4Spec};
use std::collections::{BTreeMap, HashMap};

pub const PREFIX: &str = "model.language_model.";

#[derive(Debug, Clone)]
pub struct TensorDesc {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
    Embed,
    LmHead,
    Hc,
    Gdn,
    Qsa,
    Router,
    SharedExpert,
    Experts,
    PleProj,
    PleTable,
    Mtp,
    Vision,
}

impl Group {
    pub fn name(self) -> &'static str {
        match self {
            Group::Embed => "embed_tokens",
            Group::LmHead => "lm_head",
            Group::Hc => "hc",
            Group::Gdn => "gdn",
            Group::Qsa => "qsa",
            Group::Router => "router",
            Group::SharedExpert => "shared_expert",
            Group::Experts => "routed_experts",
            Group::PleProj => "ple_other",
            Group::PleTable => "ple_ngram_table",
            Group::Mtp => "mtp",
            Group::Vision => "vision",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertFormat {
    Nvfp4PerExpert,
    Bf16Fused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleTableFormat {
    Fp8E4m3,
    Bf16,
}

/// Bytes of one group, split into 2-D matrices whose input dimension is a multiple of 32 (the ones
/// a Q8_0 profile may convert; `matrix_elems`) and everything else. The GDN `in_proj_a` /
/// `in_proj_b` matrices count as everything else: their outputs become the decay and the write
/// strength of the recurrence, where a rounding error accumulates, and they are only 7.5 MiB
/// (Qwen4 review §2.5: TandemEngine keeps them, the router and the shared-expert gate unquantised).
#[derive(Debug, Clone, Default)]
pub struct GroupBytes {
    pub bytes: u64,
    pub tensors: u64,
    pub matrix_elems: u64,
    pub matrix_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct Catalog {
    pub expert_format: ExpertFormat,
    pub ple_format: PleTableFormat,
    pub ple_rows_per_part: u64,
    pub groups: BTreeMap<Group, GroupBytes>,
}

impl Catalog {
    pub fn bytes(&self, g: Group) -> u64 {
        self.groups.get(&g).map_or(0, |x| x.bytes)
    }
}

struct Want {
    group: Group,
    dtype: &'static str,
    shape: Vec<u64>,
}

fn w(group: Group, dtype: &'static str, shape: &[u64]) -> Want {
    Want { group, dtype, shape: shape.to_vec() }
}

fn hc_tensors(m: &mut HashMap<String, Want>, base: &str, s: &Qwen4Spec, inject: bool) {
    let (n, h, r) = (s.hc.streams as u64, s.hidden as u64, s.hc.lowrank as u64);
    if inject {
        m.insert(format!("{base}.block_inject_weight.weight"), w(Group::Hc, "BF16", &[n, n * h]));
    }
    m.insert(format!("{base}.hc_norm.weight"), w(Group::Hc, "BF16", &[n * h]));
    m.insert(format!("{base}.input_mix_weight_down.weight"), w(Group::Hc, "BF16", &[r, n * h]));
    m.insert(format!("{base}.input_mix_weight_up.weight"), w(Group::Hc, "BF16", &[n * h, r]));
}

fn expected(s: &Qwen4Spec, experts: ExpertFormat, ple: PleTableFormat, ple_rows: u64) -> HashMap<String, Want> {
    let p = PREFIX;
    let (h, v) = (s.hidden as u64, s.vocab as u64);
    let mut m = HashMap::new();
    m.insert(format!("{p}embed_tokens.weight"), w(Group::Embed, "BF16", &[v, h]));
    m.insert("lm_head.weight".into(), w(Group::LmHead, "BF16", &[v, h]));
    hc_tensors(&mut m, &format!("{p}hyper_connection_mixer"), s, false);
    let g = &s.gdn;
    let (kh, vh, kd, vd) = (g.key_heads as u64, g.value_heads as u64, g.key_dim as u64, g.value_dim as u64);
    let conv = g.conv_channels();
    let q = &s.qsa;
    let (qh, kvh, hd) = (q.heads as u64, q.kv_heads as u64, q.head_dim as u64);
    let (ih, ikv, ihd) = (q.index_heads as u64, q.index_kv_heads as u64, q.index_head_dim as u64);
    let (ne, inter, si) = (s.moe.experts as u64, s.moe.inter as u64, s.moe.shared_inter as u64);
    let _ = kh;
    for (l, kind) in s.layers.iter().enumerate() {
        let b = format!("{p}layers.{l}");
        hc_tensors(&mut m, &format!("{b}.attn_hyper_connection"), s, true);
        hc_tensors(&mut m, &format!("{b}.mlp_hyper_connection"), s, true);
        match kind {
            LayerKind::Gdn => {
                let a = format!("{b}.linear_attn");
                m.insert(format!("{a}.A_log"), w(Group::Gdn, "BF16", &[vh]));
                m.insert(format!("{a}.dt_bias"), w(Group::Gdn, "BF16", &[vh]));
                m.insert(format!("{a}.conv1d.weight"), w(Group::Gdn, "BF16", &[conv, 1, g.conv_kernel as u64]));
                m.insert(format!("{a}.in_proj_a.weight"), w(Group::Gdn, "BF16", &[vh, h]));
                m.insert(format!("{a}.in_proj_b.weight"), w(Group::Gdn, "BF16", &[vh, h]));
                m.insert(format!("{a}.in_proj_qkv.weight"), w(Group::Gdn, "BF16", &[conv, h]));
                m.insert(format!("{a}.in_proj_z.weight"), w(Group::Gdn, "BF16", &[vh * vd, h]));
                m.insert(format!("{a}.norm.weight"), w(Group::Gdn, "BF16", &[vd]));
                m.insert(format!("{a}.out_proj.weight"), w(Group::Gdn, "BF16", &[h, vh * vd]));
                let _ = kd;
            }
            LayerKind::Qsa => {
                let a = format!("{b}.self_attn");
                // q_proj carries the query and its sigmoid output gate (2 x heads x head_dim rows).
                m.insert(format!("{a}.q_proj.weight"), w(Group::Qsa, "BF16", &[2 * qh * hd, h]));
                m.insert(format!("{a}.k_proj.weight"), w(Group::Qsa, "BF16", &[kvh * hd, h]));
                m.insert(format!("{a}.v_proj.weight"), w(Group::Qsa, "BF16", &[kvh * hd, h]));
                m.insert(format!("{a}.o_proj.weight"), w(Group::Qsa, "BF16", &[h, qh * hd]));
                m.insert(format!("{a}.q_norm.weight"), w(Group::Qsa, "BF16", &[hd]));
                m.insert(format!("{a}.k_norm.weight"), w(Group::Qsa, "BF16", &[hd]));
                m.insert(format!("{a}.indexer.index_qk_proj.weight"), w(Group::Qsa, "BF16", &[(ih + ikv) * ihd, h]));
                m.insert(format!("{a}.indexer.q_layernorm.weight"), w(Group::Qsa, "BF16", &[ihd]));
                m.insert(format!("{a}.indexer.k_layernorm.weight"), w(Group::Qsa, "BF16", &[ihd]));
            }
        }
        let mlp = format!("{b}.mlp");
        m.insert(format!("{mlp}.gate.weight"), w(Group::Router, "BF16", &[ne, h]));
        m.insert(format!("{mlp}.shared_expert.gate_proj.weight"), w(Group::SharedExpert, "BF16", &[si, h]));
        m.insert(format!("{mlp}.shared_expert.up_proj.weight"), w(Group::SharedExpert, "BF16", &[si, h]));
        m.insert(format!("{mlp}.shared_expert.down_proj.weight"), w(Group::SharedExpert, "BF16", &[h, si]));
        m.insert(format!("{mlp}.shared_expert_gate.weight"), w(Group::SharedExpert, "BF16", &[1, h]));
        match experts {
            ExpertFormat::Nvfp4PerExpert => {
                for e in 0..ne {
                    for (proj, rows, k) in [("gate_proj", inter, h), ("up_proj", inter, h), ("down_proj", h, inter)] {
                        let x = format!("{mlp}.experts.{e}.{proj}");
                        m.insert(format!("{x}.weight"), w(Group::Experts, "U8", &[rows, k / 2]));
                        m.insert(format!("{x}.weight_scale"), w(Group::Experts, "F8_E4M3", &[rows, k / 16]));
                        m.insert(format!("{x}.weight_scale_2"), w(Group::Experts, "F32", &[]));
                        m.insert(format!("{x}.input_scale"), w(Group::Experts, "F32", &[]));
                    }
                }
            }
            ExpertFormat::Bf16Fused => {
                m.insert(format!("{mlp}.experts.gate_up_proj"), w(Group::Experts, "BF16", &[ne, 2 * inter, h]));
                m.insert(format!("{mlp}.experts.down_proj"), w(Group::Experts, "BF16", &[ne, h, inter]));
            }
        }
        if l as u32 == s.ple.layer {
            let a = format!("{b}.ple");
            let sw = s.hc.streams as u64 * s.ple.embed_dim as u64;
            m.insert(format!("{a}.conv1d.weight"), w(Group::PleProj, "BF16", &[sw, 1, s.ple.conv_kernel as u64]));
            m.insert(format!("{a}.key_proj.weight"), w(Group::PleProj, "BF16", &[sw, h]));
            m.insert(format!("{a}.value_proj.weight"), w(Group::PleProj, "BF16", &[h, s.ple.embed_dim as u64]));
            for n in ["norm_conv", "norm_key", "norm_query"] {
                m.insert(format!("{a}.{n}.weight"), w(Group::PleProj, "BF16", &[sw]));
            }
            let e = format!("{a}.ple_embedding");
            m.insert(format!("{e}.layer_multipliers"), w(Group::PleProj, "I64", &[s.ple.ngram as u64]));
            m.insert(format!("{e}.ngram_heads_offsets"), w(Group::PleProj, "I64", &[s.ple.heads() as u64]));
            m.insert(format!("{e}.ngram_heads_vocab_sizes"), w(Group::PleProj, "I64", &[s.ple.heads() as u64]));
            let dt = match ple {
                PleTableFormat::Fp8E4m3 => {
                    m.insert(format!("{e}.ngram_embedding.weight_scale"), w(Group::PleTable, "F32", &[1]));
                    "F8_E4M3"
                }
                PleTableFormat::Bf16 => "BF16",
            };
            for i in 0..s.ple.parts {
                m.insert(format!("{e}.ngram_embedding.shard_{i}.weight"), w(Group::PleTable, dt, &[ple_rows, s.ple.head_dim() as u64]));
            }
        }
    }
    m
}

/// Builds the catalog, or every problem found (missing, unexpected, wrong dtype or shape).
pub fn build(s: &Qwen4Spec, tensors: &[TensorDesc]) -> Result<Catalog, Vec<String>> {
    let by: HashMap<&str, &TensorDesc> = tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let mut errors = Vec::new();
    if by.len() != tensors.len() {
        errors.push("duplicate tensor names".to_string());
    }
    let expert_format = if by.contains_key(format!("{PREFIX}layers.0.mlp.experts.0.gate_proj.weight").as_str()) {
        ExpertFormat::Nvfp4PerExpert
    } else if by.contains_key(format!("{PREFIX}layers.0.mlp.experts.gate_up_proj").as_str()) {
        ExpertFormat::Bf16Fused
    } else {
        errors.push("routed experts: neither NVFP4 per-expert nor fused BF16 tensors found in layer 0".into());
        return Err(errors);
    };
    let shard0 = format!("{PREFIX}layers.{}.ple.ple_embedding.ngram_embedding.shard_0.weight", s.ple.layer);
    let Some(t0) = by.get(shard0.as_str()) else {
        errors.push(format!("missing {shard0}"));
        return Err(errors);
    };
    let ple_format = match t0.dtype.as_str() {
        "F8_E4M3" => PleTableFormat::Fp8E4m3,
        "BF16" => PleTableFormat::Bf16,
        d => {
            errors.push(format!("{shard0}: unsupported dtype {d}"));
            return Err(errors);
        }
    };
    let ple_rows = t0.shape.first().copied().unwrap_or(0);
    let total_rows = ple_rows * s.ple.parts as u64;
    if ple_rows == 0 || !total_rows.is_multiple_of(s.ple.vocab_divisible_by) {
        errors.push(format!("PLE table: {} parts x {ple_rows} rows is not a positive multiple of {}", s.ple.parts, s.ple.vocab_divisible_by));
    }
    let want = expected(s, expert_format, ple_format, ple_rows);
    let mut groups: BTreeMap<Group, GroupBytes> = BTreeMap::new();
    let mut add = |g: Group, t: &TensorDesc| {
        let e = groups.entry(g).or_default();
        e.bytes += t.bytes;
        e.tensors += 1;
        let gdn_gate = t.name.ends_with(".in_proj_a.weight") || t.name.ends_with(".in_proj_b.weight");
        if t.shape.len() == 2 && t.shape[1].is_multiple_of(32) && t.shape[0] >= 32 && (t.dtype == "BF16" || t.dtype == "F16" || t.dtype == "F32") && !gdn_gate {
            e.matrix_elems += t.shape[0] * t.shape[1];
            e.matrix_bytes += t.bytes;
        }
    };
    for t in tensors {
        if t.name.starts_with("mtp.") {
            add(Group::Mtp, t);
        } else if t.name.starts_with("model.visual.") {
            add(Group::Vision, t);
        } else if let Some(x) = want.get(t.name.as_str()) {
            if t.dtype != x.dtype || t.shape != x.shape {
                errors.push(format!("{}: {} {:?}, expected {} {:?}", t.name, t.dtype, t.shape, x.dtype, x.shape));
            }
            add(x.group, t);
        } else {
            errors.push(format!("unexpected tensor {} ({} {:?})", t.name, t.dtype, t.shape));
        }
    }
    let mut missing: Vec<&String> = want.keys().filter(|k| !by.contains_key(k.as_str())).collect();
    missing.sort();
    let n_missing = missing.len();
    for k in missing.into_iter().take(20) {
        errors.push(format!("missing {k}"));
    }
    if n_missing > 20 {
        errors.push(format!("... {} more missing", n_missing - 20));
    }
    if errors.is_empty() {
        Ok(Catalog { expert_format, ple_format, ple_rows_per_part: ple_rows, groups })
    } else {
        Err(errors)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::qwen4::config::tests::release;

    fn esize(d: &str) -> u64 {
        match d {
            "F32" | "I32" => 4,
            "BF16" | "F16" => 2,
            "I64" => 8,
            _ => 1,
        }
    }

    /// The release NVFP4 checkpoint's trunk as the spec expects it (rows per PLE part as released).
    pub(crate) fn release_tensors(s: &Qwen4Spec) -> Vec<TensorDesc> {
        tensors_as(s, ExpertFormat::Nvfp4PerExpert, PleTableFormat::Fp8E4m3)
    }

    fn tensors_as(s: &Qwen4Spec, ef: ExpertFormat, pf: PleTableFormat) -> Vec<TensorDesc> {
        let mut v: Vec<TensorDesc> = expected(s, ef, pf, 1_250_028)
            .into_iter()
            .map(|(name, x)| TensorDesc { bytes: x.shape.iter().product::<u64>() * esize(x.dtype), name, dtype: x.dtype.to_string(), shape: x.shape })
            .collect();
        v.sort_by(|a, b| a.name.cmp(&b.name));
        v
    }

    #[test]
    fn release_catalog_matches_header_bytes() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let c = build(&s, &release_tensors(&s)).unwrap();
        assert_eq!(c.expert_format, ExpertFormat::Nvfp4PerExpert);
        // Group bytes measured from the 11 RadixArk NVFP4 shard headers (7d83fac3).
        assert_eq!(c.bytes(Group::Experts), 18_119_639_040);
        assert_eq!(c.bytes(Group::Gdn), 2_023_107_840);
        // Q8_0-eligible GDN matrices per layer: in_proj_qkv (8192 rows), in_proj_z (4096), out_proj (4096 inputs);
        // not in_proj_a / in_proj_b (v3.0.190).
        assert_eq!(c.groups[&Group::Gdn].matrix_elems, 30 * (8192 + 4096 + 4096) * 2048);
        assert_eq!(c.bytes(Group::Hc), 686_047_232);
        assert_eq!(c.bytes(Group::Qsa), 571_489_280);
        assert_eq!(c.bytes(Group::SharedExpert), 251_822_080);
        assert_eq!(c.bytes(Group::Router), 41_943_040);
        assert_eq!(c.bytes(Group::PleProj), 42_058_008);
        assert_eq!(c.bytes(Group::PleTable), 20_480_458_756);
        assert_eq!(c.bytes(Group::Embed), 1_017_118_720);
        assert_eq!(c.bytes(Group::LmHead), 1_017_118_720);
    }

    #[test]
    fn official_bf16_catalog_matches_header_bytes() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let c = build(&s, &tensors_as(&s, ExpertFormat::Bf16Fused, PleTableFormat::Bf16)).unwrap();
        assert_eq!((c.expert_format, c.ple_format), (ExpertFormat::Bf16Fused, PleTableFormat::Bf16));
        // Measured from the 33 Qwen/Qwen4-35B-A3B shard headers (849378c); the other groups equal the NVFP4 release.
        assert_eq!(c.bytes(Group::Experts), 64_424_509_440);
        assert_eq!(c.bytes(Group::PleTable), 40_960_917_504);
        assert_eq!(c.bytes(Group::Gdn), 2_023_107_840);
    }

    #[test]
    fn rejects_missing_extra_and_misshaped() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let base = release_tensors(&s);
        let gone = format!("{PREFIX}layers.7.mlp.experts.200.down_proj.weight_scale_2");
        let v: Vec<TensorDesc> = base.iter().filter(|t| t.name != gone).cloned().collect();
        assert!(build(&s, &v).unwrap_err().iter().any(|e| e == &format!("missing {gone}")));
        let mut v = base.clone();
        v.push(TensorDesc { name: format!("{PREFIX}layers.40.linear_attn.A_log"), dtype: "BF16".into(), shape: vec![32], bytes: 64 });
        assert!(build(&s, &v).unwrap_err().iter().any(|e| e.starts_with("unexpected tensor")));
        let mut v = base.clone();
        let i = v.iter().position(|t| t.name == format!("{PREFIX}layers.3.self_attn.q_proj.weight")).unwrap();
        v[i].shape = vec![4096, 2048];
        assert!(build(&s, &v).unwrap_err().iter().any(|e| e.contains("q_proj.weight: BF16 [4096, 2048]")));
        let mut v = base.clone();
        let i = v.iter().position(|t| t.name == format!("{PREFIX}layers.0.mlp.experts.5.up_proj.weight_scale")).unwrap();
        v[i].dtype = "U8".into();
        assert!(build(&s, &v).is_err());
        // An attention layer where the spec has GDN.
        let mut r = release();
        r["text_config"]["layer_types"][3] = serde_json::json!("linear_attention");
        r["text_config"].as_object_mut().unwrap().remove("full_attention_interval");
        let s2 = Qwen4Spec::from_value(&r).unwrap();
        assert!(build(&s2, &base).is_err());
    }
}
