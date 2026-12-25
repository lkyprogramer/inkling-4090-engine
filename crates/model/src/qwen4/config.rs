// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Qwen4-35B-A3B (`qwen4_moe`) model specification read from the release `config.json`.
//!
//! Every field the backend depends on must be present. The transformers configuration defaults
//! differ from the release for several of them (`hc_lowrank` 320 vs 256, `indexer_head_dim` 256 vs
//! 128, `split_ngram_parts` 512 vs 128, `ngram_vocab_size_base` 20M vs 10M), so a missing field is
//! an error rather than a default. The one exception is `norm_topk_prob`, absent from the release
//! and `True` in transformers; the spec records that the default was used. Unknown layer labels,
//! gate types or state dtypes are errors, never mapped to a neighbouring behaviour.

use astral_core::{AstralError, Result};
use serde_json::Value;
use std::path::Path;

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("qwen4 config: {m}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet linear attention (`linear_attention`).
    Gdn,
    /// Indexed sparse attention (`full_attention` with an indexer, normalised by transformers to `indexed_attention`).
    Qsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateKind {
    Silu,
    Sigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateDtype {
    F32,
    Bf16,
}

#[derive(Debug, Clone)]
pub struct GdnSpec {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub conv_kernel: u32,
    pub state_dtype: StateDtype,
    pub output_gate: GateKind,
}

impl GdnSpec {
    /// Channels of the causal conv over [q | k | v].
    pub fn conv_channels(&self) -> u64 {
        2 * self.key_heads as u64 * self.key_dim as u64 + self.value_heads as u64 * self.value_dim as u64
    }
}

#[derive(Debug, Clone)]
pub struct QsaSpec {
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub rope_theta: f64,
    pub index_heads: u32,
    pub index_kv_heads: u32,
    pub index_head_dim: u32,
    /// Tokens pooled into one indexer block.
    pub compress: u32,
    /// Token budget of the selection (blocks x compress).
    pub budget: u32,
}

impl QsaSpec {
    /// Complete blocks a query may select.
    pub fn block_topk(&self) -> u32 {
        self.budget / self.compress
    }

    /// Positions a query can see at most: the selected complete blocks plus an incomplete tail.
    pub fn max_visible(&self) -> u32 {
        self.budget + self.compress - 1
    }
}

#[derive(Debug, Clone)]
pub struct MoeSpec {
    pub experts: u32,
    pub top_k: u32,
    pub inter: u32,
    pub shared_inter: u32,
    pub norm_topk_prob: bool,
    pub norm_topk_prob_defaulted: bool,
}

#[derive(Debug, Clone)]
pub struct HcSpec {
    pub streams: u32,
    pub lowrank: u32,
}

#[derive(Debug, Clone)]
pub struct PleSpec {
    /// Zero-based weight layer (`ple_layer_ids` is one-based: [2] is `layers.1.ple`).
    pub layer: u32,
    pub ngram: u32,
    pub heads_per_ngram: u32,
    pub embed_dim: u32,
    pub conv_kernel: u32,
    /// Dilation of the PLE conv: transformers uses `ngram_size`.
    pub dilation: u32,
    pub parts: u32,
    pub vocab_base: u64,
    pub vocab_divisible_by: u64,
    /// Hash seed; transformers defaults it to 1234 when the config omits it (the release does).
    pub seed: u64,
}

impl PleSpec {
    /// Hash heads: bigram and trigram (`ngram - 1` sizes) times `heads_per_ngram`.
    pub fn heads(&self) -> u32 {
        (self.ngram - 1) * self.heads_per_ngram
    }

    pub fn head_dim(&self) -> u32 {
        self.embed_dim / self.heads()
    }

    /// Past conv inputs one token needs: (kernel - 1) x dilation.
    pub fn history_rows(&self) -> u32 {
        (self.conv_kernel - 1) * self.dilation
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4Spec {
    pub hidden: u32,
    pub layers: Vec<LayerKind>,
    pub vocab: u32,
    pub rms_eps: f64,
    pub max_positions: u64,
    pub bos: u32,
    pub eos: Vec<u32>,
    pub mrope_interleaved: bool,
    pub mrope_section: Vec<u32>,
    pub mtp_layers: u32,
    pub gdn: GdnSpec,
    pub qsa: QsaSpec,
    pub moe: MoeSpec,
    pub hc: HcSpec,
    pub ple: PleSpec,
}

fn get<'a>(v: &'a Value, k: &str) -> Result<&'a Value> {
    v.get(k).filter(|x| !x.is_null()).ok_or_else(|| bad(format!("missing {k}")))
}

fn uint(v: &Value, k: &str) -> Result<u64> {
    get(v, k)?.as_u64().ok_or_else(|| bad(format!("{k} is not a non-negative integer")))
}

fn u32f(v: &Value, k: &str) -> Result<u32> {
    let x = uint(v, k)?;
    u32::try_from(x).map_err(|_| bad(format!("{k} = {x} does not fit u32")))
}

fn pos(v: &Value, k: &str) -> Result<u32> {
    let x = u32f(v, k)?;
    if x == 0 {
        return Err(bad(format!("{k} must be positive")));
    }
    Ok(x)
}

fn float(v: &Value, k: &str) -> Result<f64> {
    get(v, k)?.as_f64().ok_or_else(|| bad(format!("{k} is not a number")))
}

fn ids(v: &Value, k: &str) -> Result<Vec<u32>> {
    let x = get(v, k)?;
    let list: Vec<&Value> = match x.as_array() {
        Some(a) => a.iter().collect(),
        None => vec![x],
    };
    list.iter().map(|e| e.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| bad(format!("{k} has a non-integer entry")))).collect()
}

fn check(cond: bool, m: impl FnOnce() -> String) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(bad(m()))
    }
}

impl Qwen4Spec {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let v: Value = serde_json::from_slice(&std::fs::read(path.as_ref())?).map_err(|e| bad(format!("JSON: {e}")))?;
        Self::from_value(&v)
    }

    /// Accepts the release config (`text_config` nested) or the text config itself.
    pub fn from_value(root: &Value) -> Result<Self> {
        let t = root.get("text_config").unwrap_or(root);
        let mt = get(t, "model_type")?.as_str().unwrap_or_default();
        check(mt == "qwen4_moe_text" || mt == "qwen4_moe", || format!("model_type {mt:?} is not qwen4_moe(_text)"))?;
        if let Some(tie) = root.get("tie_word_embeddings").or_else(|| t.get("tie_word_embeddings")) {
            check(tie == &Value::Bool(false), || "tie_word_embeddings must be false (separate embedding and head)".into())?;
        }

        let hidden = pos(t, "hidden_size")?;
        let n_layers = pos(t, "num_hidden_layers")?;
        let labels = get(t, "layer_types")?.as_array().ok_or_else(|| bad("layer_types is not an array".into()))?;
        check(labels.len() == n_layers as usize, || format!("layer_types has {} entries for {n_layers} layers", labels.len()))?;
        let mut layers = Vec::with_capacity(labels.len());
        for (i, l) in labels.iter().enumerate() {
            layers.push(match l.as_str() {
                Some("linear_attention") => LayerKind::Gdn,
                Some("full_attention") | Some("indexed_attention") => LayerKind::Qsa,
                other => return Err(bad(format!("layer {i}: unknown layer type {other:?}"))),
            });
        }
        if let Some(iv) = t.get("full_attention_interval").and_then(Value::as_u64) {
            for (i, k) in layers.iter().enumerate() {
                let want = if (i as u64 + 1).is_multiple_of(iv.max(1)) { LayerKind::Qsa } else { LayerKind::Gdn };
                check(*k == want, || format!("layer {i} is {k:?}, full_attention_interval {iv} says {want:?}"))?;
            }
        }

        let gate = match get(t, "output_gate_type")?.as_str() {
            Some("sigmoid") => GateKind::Sigmoid,
            Some("silu") | Some("swish") => GateKind::Silu,
            other => return Err(bad(format!("unknown output_gate_type {other:?}"))),
        };
        let state_dtype = match get(t, "mamba_ssm_dtype")?.as_str() {
            Some("float32") => StateDtype::F32,
            Some("bfloat16") => StateDtype::Bf16,
            other => return Err(bad(format!("unknown mamba_ssm_dtype {other:?}"))),
        };
        let gdn = GdnSpec {
            key_heads: pos(t, "linear_num_key_heads")?,
            value_heads: pos(t, "linear_num_value_heads")?,
            key_dim: pos(t, "linear_key_head_dim")?,
            value_dim: pos(t, "linear_value_head_dim")?,
            conv_kernel: pos(t, "linear_conv_kernel_dim")?,
            state_dtype,
            output_gate: gate,
        };
        check(gdn.value_heads.is_multiple_of(gdn.key_heads), || format!("GDN value heads {} not a multiple of key heads {}", gdn.value_heads, gdn.key_heads))?;

        let head_dim = pos(t, "head_dim")?;
        let prf = float(t, "partial_rotary_factor")?;
        let rot = head_dim as f64 * prf;
        check(rot.fract() == 0.0 && rot >= 2.0 && (rot as u32).is_multiple_of(2) && rot as u32 <= head_dim, || format!("partial_rotary_factor {prf} gives rotary dim {rot}"))?;
        let rope = t.get("rope_parameters");
        let rope_theta = match rope.and_then(|r| r.get("rope_theta")).and_then(Value::as_f64) {
            Some(x) => x,
            None => float(t, "rope_theta")?,
        };
        let qsa = QsaSpec {
            heads: pos(t, "num_attention_heads")?,
            kv_heads: pos(t, "num_key_value_heads")?,
            head_dim,
            rotary_dim: rot as u32,
            rope_theta,
            index_heads: pos(t, "indexer_n_heads")?,
            index_kv_heads: pos(t, "indexer_kv_heads")?,
            index_head_dim: pos(t, "indexer_head_dim")?,
            compress: pos(t, "indexer_compress_ratio")?,
            budget: pos(t, "indexer_budget")?,
        };
        check(qsa.heads.is_multiple_of(qsa.kv_heads), || format!("attention heads {} not a multiple of KV heads {}", qsa.heads, qsa.kv_heads))?;
        check(qsa.index_heads.is_multiple_of(qsa.index_kv_heads), || "indexer heads not a multiple of indexer KV heads".into())?;
        // Far above any release: products of these size device buffers that kernels index.
        check(hidden <= 1 << 16 && qsa.heads <= 256 && qsa.head_dim <= 1024 && qsa.index_heads <= 256 && qsa.index_head_dim <= 1024 && qsa.budget <= 1 << 16, || {
            format!("sizes out of range: hidden {hidden}, heads {} of {}, indexer heads {} of {}, indexer budget {}", qsa.heads, qsa.head_dim, qsa.index_heads, qsa.index_head_dim, qsa.budget)
        })?;
        check(qsa.budget.is_multiple_of(qsa.compress), || format!("indexer budget {} not a multiple of compress ratio {}", qsa.budget, qsa.compress))?;

        let (norm_topk_prob, norm_topk_prob_defaulted) = match t.get("norm_topk_prob").and_then(Value::as_bool) {
            Some(b) => (b, false),
            None => (true, true),
        };
        let moe = MoeSpec {
            experts: pos(t, "num_experts")?,
            top_k: pos(t, "num_experts_per_tok")?,
            inter: pos(t, "moe_intermediate_size")?,
            shared_inter: pos(t, "shared_expert_intermediate_size")?,
            norm_topk_prob,
            norm_topk_prob_defaulted,
        };
        check(moe.top_k <= moe.experts, || "num_experts_per_tok exceeds num_experts".into())?;

        let hc = HcSpec { streams: pos(t, "hc_count")?, lowrank: pos(t, "hc_lowrank")? };

        let ple_ids = ids(t, "ple_layer_ids")?;
        check(ple_ids.len() == 1, || format!("supported: exactly one PLE layer, config lists {ple_ids:?}"))?;
        check(ple_ids[0] >= 1 && ple_ids[0] <= n_layers, || format!("ple_layer_ids {ple_ids:?} are one-based and must lie in 1..={n_layers}"))?;
        let ngram = pos(t, "ngram_size")?;
        check(ngram >= 2, || "ngram_size must be at least 2".into())?;
        let ple = PleSpec {
            layer: ple_ids[0] - 1,
            ngram,
            heads_per_ngram: pos(t, "heads_per_ngram")?,
            embed_dim: pos(t, "ple_embed_dim")?,
            conv_kernel: pos(t, "ple_conv_kernel_size")?,
            dilation: ngram,
            parts: pos(t, "split_ngram_parts")?,
            vocab_base: uint(t, "ngram_vocab_size_base")?,
            vocab_divisible_by: uint(t, "make_ngram_vocab_size_divisible_by")?.max(1),
            seed: t.get("seed").and_then(Value::as_u64).unwrap_or(1234),
        };
        check(ple.embed_dim == hidden, || format!("supported: ple_embed_dim == hidden_size (got {} vs {hidden})", ple.embed_dim))?;
        check(ple.embed_dim.is_multiple_of(ple.heads()), || format!("ple_embed_dim {} not divisible by {} hash heads", ple.embed_dim, ple.heads()))?;

        let sec = rope.and_then(|r| r.get("mrope_section")).and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect()).unwrap_or_default();
        let spec = Self {
            hidden,
            vocab: pos(t, "vocab_size")?,
            rms_eps: float(t, "rms_norm_eps")?,
            max_positions: uint(t, "max_position_embeddings")?,
            bos: ids(t, "bos_token_id")?.first().copied().ok_or_else(|| bad("empty bos_token_id".into()))?,
            eos: ids(t, "eos_token_id")?,
            mrope_interleaved: rope.and_then(|r| r.get("mrope_interleaved")).and_then(Value::as_bool).unwrap_or(false),
            mrope_section: sec,
            mtp_layers: t.get("mtp_num_hidden_layers").and_then(Value::as_u64).unwrap_or(0) as u32,
            layers,
            gdn,
            qsa,
            moe,
            hc,
            ple,
        };
        if !spec.mrope_section.is_empty() {
            let s: u32 = spec.mrope_section.iter().sum();
            check(2 * s == spec.qsa.rotary_dim, || format!("mrope_section {:?} sums to {s}, rotary dim is {}", spec.mrope_section, spec.qsa.rotary_dim))?;
        }
        Ok(spec)
    }

    pub fn n_layers(&self) -> u32 {
        self.layers.len() as u32
    }

    pub fn count(&self, k: LayerKind) -> u32 {
        self.layers.iter().filter(|&&x| x == k).count() as u32
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    /// The release text config (RadixArk NVFP4 7d83fac3 = Qwen 849378c), with the vision part left out.
    /// The release text config (RadixArk NVFP4 7d83fac3 = Qwen 849378c), with the vision part left out.
    pub(crate) fn release() -> Value {
        let types: Vec<&str> = (0..40).map(|i| if (i + 1) % 4 == 0 { "full_attention" } else { "linear_attention" }).collect();
        // A string rather than one json! literal: the literal exceeds the macro recursion limit.
        let mut v: Value = serde_json::from_str(RELEASE_TEXT_CONFIG).unwrap();
        v["text_config"]["layer_types"] = json!(types);
        v
    }

    const RELEASE_TEXT_CONFIG: &str = r#"{"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "tie_word_embeddings": false, "text_config": {
        "bos_token_id": 248044, "eos_token_id": 248044, "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256,
        "heads_per_ngram": 8, "hidden_size": 2048, "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
        "indexer_kv_heads": 1, "indexer_n_heads": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
        "mamba_ssm_dtype": "float32", "max_position_embeddings": 1048576, "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
        "mtp_num_hidden_layers": 1, "ngram_size": 3, "ngram_vocab_size_base": 10000000, "num_attention_heads": 16, "num_experts": 256,
        "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2, "output_gate_type": "sigmoid",
        "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [2], "rms_norm_eps": 1e-6,
        "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
        "shared_expert_intermediate_size": 512, "split_ngram_parts": 128, "tie_word_embeddings": false, "vocab_size": 248320
    }}"#;

    #[test]
    fn release_config() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        assert_eq!((s.hidden, s.n_layers(), s.count(LayerKind::Gdn), s.count(LayerKind::Qsa)), (2048, 40, 30, 10));
        assert_eq!(s.layers[3], LayerKind::Qsa);
        assert_eq!((s.qsa.rotary_dim, s.qsa.block_topk(), s.qsa.max_visible()), (64, 512, 2051));
        assert_eq!(s.gdn.conv_channels(), 8192);
        assert_eq!(s.gdn.output_gate, GateKind::Sigmoid);
        assert_eq!((s.ple.layer, s.ple.heads(), s.ple.head_dim(), s.ple.history_rows()), (1, 16, 128, 9));
        assert!(s.moe.norm_topk_prob && s.moe.norm_topk_prob_defaulted);
        assert_eq!((s.bos, s.eos.clone()), (248044, vec![248044]));
    }

    fn with(k: &str, v: Value) -> Value {
        let mut r = release();
        r["text_config"][k] = v;
        r
    }

    fn without(k: &str) -> Value {
        let mut r = release();
        r["text_config"].as_object_mut().unwrap().remove(k);
        r
    }

    #[test]
    fn rejects_defaults_and_unknown_labels() {
        for k in ["hc_lowrank", "indexer_head_dim", "split_ngram_parts", "ngram_vocab_size_base", "output_gate_type", "mamba_ssm_dtype", "ple_layer_ids"] {
            let e = Qwen4Spec::from_value(&without(k)).unwrap_err().to_string();
            assert!(e.contains(&format!("missing {k}")), "{k}: {e}");
        }
        let mut r = release();
        r["text_config"]["layer_types"][5] = json!("sliding_attention");
        assert!(Qwen4Spec::from_value(&r).unwrap_err().to_string().contains("unknown layer type"));
        let mut r = release();
        r["text_config"]["layer_types"][4] = json!("full_attention");
        assert!(Qwen4Spec::from_value(&r).unwrap_err().to_string().contains("full_attention_interval"));
        assert!(Qwen4Spec::from_value(&with("output_gate_type", json!("gelu"))).unwrap_err().to_string().contains("output_gate_type"));
        assert!(Qwen4Spec::from_value(&with("ple_layer_ids", json!([0]))).unwrap_err().to_string().contains("one-based"));
        assert!(Qwen4Spec::from_value(&with("ple_layer_ids", json!([2, 3]))).is_err());
        assert!(Qwen4Spec::from_value(&with("partial_rotary_factor", json!(0.3))).is_err());
        let mut r = release();
        r["tie_word_embeddings"] = json!(true);
        assert!(Qwen4Spec::from_value(&r).unwrap_err().to_string().contains("tie_word_embeddings"));
    }
}
