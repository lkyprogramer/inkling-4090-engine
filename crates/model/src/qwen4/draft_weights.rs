// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The DFlash2 checkpoint contract shared by preflight and both weight readers. These are
//! references to the shard headers. Only the readers request tensor contents.

use super::draft_ref::DraftSpec;
use astral_core::{AstralError, Result};
use astral_loader::safetensors::StTensor;
use astral_loader::safetensors_set::SafetensorsSet;

pub(super) const MAX_TENSOR_BYTES: u64 = 1 << 30;

pub(super) struct Layer<'a> {
    pub q: &'a StTensor,
    pub k: &'a StTensor,
    pub v: &'a StTensor,
    pub o: &'a StTensor,
    pub gate: &'a StTensor,
    pub up: &'a StTensor,
    pub down: &'a StTensor,
    pub aproj: &'a StTensor,
    pub mproj: &'a StTensor,
    pub abase: &'a StTensor,
    pub mbase: &'a StTensor,
    pub in_ln: &'a StTensor,
    pub post_ln: &'a StTensor,
    pub q_norm: &'a StTensor,
    pub k_norm: &'a StTensor,
}

pub(super) struct DraftWeights<'a> {
    pub layers: Vec<Layer<'a>>,
    pub fc: &'a StTensor,
    pub sel: &'a StTensor,
    pub pred: &'a StTensor,
    pub succ: &'a StTensor,
    pub hidden_norm: &'a StTensor,
    pub norm: &'a StTensor,
}

impl DraftSpec {
    /// Check every required tensor before the first read or upload. The feature width is
    /// supplied by the target, except in the standalone CPU reference which infers it from FC.
    pub(super) fn weights<'a>(&self, set: &'a SafetensorsSet, target_hidden: usize) -> Result<DraftWeights<'a>> {
        let bad = |m: String| AstralError::Invalid(format!("qwen4 draft: {m}"));
        let expected = 15 * self.layers + 6;
        if set.len() != expected {
            return Err(bad(format!("{} tensors, expected {expected}", set.len())));
        }
        let tensor = |name: &str, shape: &[usize]| -> Result<&'a StTensor> {
            let t = set.tensor(name).ok_or_else(|| bad(format!("missing {name}")))?;
            if t.dtype != "BF16" || t.shape.iter().copied().ne(shape.iter().map(|&n| n as u64)) {
                return Err(bad(format!("{name}: {} {:?}, expected BF16 {shape:?}", t.dtype, t.shape)));
            }
            if t.len > MAX_TENSOR_BYTES {
                return Err(bad(format!("{name}: {} bytes exceeds the {MAX_TENSOR_BYTES}-byte limit", t.len)));
            }
            Ok(t)
        };
        let (h, hd, k) = (self.hidden, self.head_dim, self.conv_kernel);
        let (qw, kvw) = (self.heads * hd, self.kv_heads * hd);
        let g = 2usize.checked_mul(k).and_then(|n| n.checked_mul(h / self.conv_group)).ok_or_else(|| bad("convolution width overflow".into()))?;
        let fc_in = self.target_layer_ids.len().checked_mul(target_hidden).ok_or_else(|| bad("feature width overflow".into()))?;
        let mut layers = Vec::with_capacity(self.layers);
        for i in 0..self.layers {
            let t = |n: &str, shape: &[usize]| tensor(&format!("layers.{i}.{n}"), shape);
            layers.push(Layer {
                q: t("self_attn.q_proj.weight", &[qw, h])?,
                k: t("self_attn.k_proj.weight", &[kvw, h])?,
                v: t("self_attn.v_proj.weight", &[kvw, h])?,
                o: t("self_attn.o_proj.weight", &[h, qw])?,
                gate: t("mlp.gate_proj.weight", &[self.inter, h])?,
                up: t("mlp.up_proj.weight", &[self.inter, h])?,
                down: t("mlp.down_proj.weight", &[h, self.inter])?,
                aproj: t("attention_conv.kernel_projection.weight", &[g, h])?,
                mproj: t("mlp_conv.kernel_projection.weight", &[g, h])?,
                abase: t("attention_conv.base_kernel", &[2, k, h])?,
                mbase: t("mlp_conv.base_kernel", &[2, k, h])?,
                in_ln: t("input_layernorm.weight", &[h])?,
                post_ln: t("post_attention_layernorm.weight", &[h])?,
                q_norm: t("self_attn.q_norm.weight", &[hd])?,
                k_norm: t("self_attn.k_norm.weight", &[hd])?,
            });
        }
        Ok(DraftWeights {
            layers,
            fc: tensor("fc.weight", &[h, fc_in])?,
            sel: tensor("candidate_selector.hidden_projection.weight", &[self.selector_rank, h])?,
            pred: tensor("candidate_selector.predecessor_codebook", &[self.vocab, self.selector_rank])?,
            succ: tensor("candidate_selector.successor_codebook", &[self.vocab, self.selector_rank])?,
            hidden_norm: tensor("hidden_norm.weight", &[h])?,
            norm: tensor("norm.weight", &[h])?,
        })
    }
}
