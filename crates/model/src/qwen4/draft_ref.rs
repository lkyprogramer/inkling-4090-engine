// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! CPU reference (f64) for the RadixArk Qwen4 DFlash2 draft (Q4-11), transcribed from SpecForge
//! `9d585d67` (`DFlash2DraftModel` with its fusion, decoder, GQA, grouped causal convolution and
//! candidate selector) for one request; Lab Qwen4 review §2.6.
//!
//! One proposal step at committed length `p` (the target has run positions `0..p`; its last verify
//! produced the anchor token for position `p`):
//! - Context: position `j < p` carries the target features of `target_layer_ids`, concatenated in
//!   that order, projected by `fc` (no bias) and RMS-normalised by `hidden_norm`. Every layer keeps
//!   `k_norm(k_proj ctx)` rotated at `j` and `v_proj ctx` ([`DraftCache`]); no input norm or
//!   convolution touches the context.
//! - Block: `[anchor, mask, ..]` (`block` rows) at positions `p..p + block`, embedded with the
//!   target's raw `embed_tokens` rows. Each layer is pre-norm with a plain residual. Attention and
//!   MLP each normalise (`w x / rms(x)`, no `1 + w`), project both convolution sides' coefficients
//!   from that normalised input, convolve it, run the sublayer, convolve its output and add it.
//! - Convolution ([`conv`]): local to the block. Row `t` adds rows `t - tap` for `tap < kernel`
//!   and `tap <= t` (the first row has no left neighbour), weighted by a per-channel base plus a
//!   per-group term projected from row `t`.
//! - Attention: GQA (query head `h` reads KV head `h / (heads / kv_heads)`); q and k normalised per
//!   head before rotate-half RoPE; scale `head_dim^-0.5`; no bias, gate or sink. Row `t` sees the
//!   context positions `j < p` with `p + t - j < window` and the block rows `0..=t` (causal).
//! - Output: `norm` of the last hidden. Rows `1..block` go through the target's `lm_head`; the
//!   `top_k` logits of a row are its candidates (ties: lower id). [`walk`] picks one per row with
//!   `logit + sum_r pred[prev]_r (W h)_r succ[cand]_r`, `prev` the anchor for row 1 and the previous
//!   pick after it; the first maximum wins.
//!
//! The tests check this structure on a small seeded draft, and the whole proposal step against
//! SpecForge itself on a seeded two-layer draft (`testdata/draft_oracle.json`).

use super::plan::{DraftTaps, TapStyle};
use super::qsa_ref::rope;
use super::reference::{matvec, silu, TableRows};
use astral_core::{AstralError, Result};
use astral_loader::safetensors_set::SafetensorsSet;
use astral_quant::bf16_to_f32;
use serde_json::{json, Value};
use std::path::Path;

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("qwen4 draft: {m}"))
}

/// The draft configuration this reference implements. [`DraftSpec::from_value`] rejects the options
/// it does not: logit softcap or scaling, attention sinks or value scaling, a projector, the `1 + w`
/// norm, non-causal or full attention, partial or interleaved RoPE, an own embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftSpec {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub eps: f64,
    pub rope_theta: f64,
    pub window: usize,
    pub block: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token: u32,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub top_k: usize,
    pub vocab: usize,
}

impl DraftSpec {
    /// The plan's view of this draft's taps: the config ids exactly as the checkpoint gives them
    /// (never pre-shifted) and the style that resolves them. The one place a style shifts an id is
    /// [`DraftTaps::tap_layer_ids`].
    pub fn taps(&self, style: TapStyle) -> DraftTaps {
        DraftTaps { config_layer_ids: self.target_layer_ids.iter().map(|&k| k as u32).collect(), style }
    }

    pub fn from_value(v: &Value) -> Result<Self> {
        let u = |o: &Value, k: &str| o.get(k).and_then(Value::as_u64).map(|x| x as usize).ok_or_else(|| bad(format!("{k} missing or not an unsigned integer")));
        let is = |o: &Value, k: &str, want: Value| -> Result<()> {
            let got = o.get(k).unwrap_or(&Value::Null);
            if *got == want {
                Ok(())
            } else {
                Err(bad(format!("{k} = {got}; this reference implements {want}")))
            }
        };
        let d = v.get("dflash_config").ok_or_else(|| bad("no dflash_config".into()))?;
        is(v, "architectures", json!(["DFlash2DraftModel"]))?;
        for (k, want) in [
            ("use_gemma_norm", json!(false)),
            ("is_causal", json!(true)),
            ("use_sliding_window", json!(true)),
            ("attention_bias", json!(false)),
            ("hidden_act", json!("silu")),
            ("has_embed_tokens", json!(false)),
            ("tie_word_embeddings", json!(false)),
            ("partial_rotary_factor", json!(1.0)),
            ("is_neox_style", json!(true)),
        ] {
            is(v, k, want)?;
        }
        is(&v["rope_parameters"], "rope_type", json!("default"))?;
        for (k, want) in [
            ("attention_mode", json!("gqa")),
            ("output_multiplier", json!(1.0)),
            ("final_logit_softcapping", Value::Null),
            ("projector_type", Value::Null),
            ("attention_sink_bias", json!(false)),
            ("attention_value_scale", Value::Null),
        ] {
            is(d, k, want)?;
        }
        let ids: Vec<usize> = d
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("no target_layer_ids".into()))?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("target_layer_ids are not unsigned integers".into()))?;
        let s = DraftSpec {
            hidden: u(v, "hidden_size")?,
            layers: u(v, "num_hidden_layers")?,
            heads: u(v, "num_attention_heads")?,
            kv_heads: u(v, "num_key_value_heads")?,
            head_dim: u(v, "head_dim")?,
            inter: u(v, "intermediate_size")?,
            eps: v.get("rms_norm_eps").and_then(Value::as_f64).ok_or_else(|| bad("no rms_norm_eps".into()))?,
            rope_theta: v.get("rope_theta").and_then(Value::as_f64).ok_or_else(|| bad("no rope_theta".into()))?,
            window: u(v, "sliding_window")?,
            block: u(d, "block_size")?,
            target_layer_ids: ids,
            mask_token: u32::try_from(u(d, "mask_token_id")?).map_err(|_| bad("mask_token_id exceeds u32".into()))?,
            conv_kernel: u(d, "conv_kernel_size")?,
            conv_group: u(d, "conv_group_size")?,
            selector_rank: u(d, "selector_rank")?,
            top_k: u(d, "selector_top_k")?,
            vocab: u(v, "vocab_size")?,
        };
        let types = v.get("layer_types").and_then(Value::as_array).ok_or_else(|| bad("no layer_types".into()))?;
        let checks = [
            (u(v, "block_size")? == s.block, "block_size differs from dflash_config.block_size"),
            (u(v, "draft_vocab_size")? == s.vocab, "draft_vocab_size differs from vocab_size"),
            (types.len() == s.layers && types.iter().all(|t| t == "sliding_attention"), "every layer must be sliding_attention"),
            (!s.target_layer_ids.is_empty() && s.target_layer_ids.windows(2).all(|w| w[0] < w[1]), "target_layer_ids must be strictly ascending"),
            (s.layers > 0 && s.hidden > 0 && s.inter > 0, "empty model"),
            (s.kv_heads > 0 && s.heads.is_multiple_of(s.kv_heads), "heads must be a multiple of kv_heads"),
            (s.head_dim > 0 && s.head_dim.is_multiple_of(2), "head_dim must be even"),
            (s.conv_group > 0 && s.hidden.is_multiple_of(s.conv_group), "conv_group_size must divide hidden_size"),
            (s.conv_kernel > 0 && s.conv_kernel <= s.block, "conv_kernel_size must be in 1..=block_size"),
            (s.block > 1 && s.block <= s.window, "block_size must be in 2..=sliding_window"),
            (s.selector_rank > 0 && s.top_k > 0 && s.top_k <= s.vocab && (s.mask_token as usize) < s.vocab, "selector or mask token out of range"),
        ];
        match checks.iter().find(|(ok, _)| !ok) {
            Some((_, m)) => Err(bad((*m).to_string())),
            None => Ok(s),
        }
    }
}

/// One convolution of a sublayer: `base_kernel` `[side][tap][hidden]` (side 0 before the sublayer,
/// 1 after) and `kernel_projection.weight` `[side][tap][group]` rows of `hidden`.
#[derive(Debug, Clone)]
pub struct Conv {
    pub base: Vec<f64>,
    pub proj: Vec<f64>,
}

/// Row-major weights as released (`[out][in]`); the norms are `[hidden]` or `[head_dim]`.
#[derive(Debug, Clone)]
pub struct DraftLayer {
    pub input_norm: Vec<f64>,
    pub post_norm: Vec<f64>,
    pub q_proj: Vec<f64>,
    pub k_proj: Vec<f64>,
    pub v_proj: Vec<f64>,
    pub o_proj: Vec<f64>,
    pub q_norm: Vec<f64>,
    pub k_norm: Vec<f64>,
    pub gate: Vec<f64>,
    pub up: Vec<f64>,
    pub down: Vec<f64>,
    pub attn_conv: Conv,
    pub mlp_conv: Conv,
}

#[derive(Debug)]
pub struct Draft {
    pub spec: DraftSpec,
    /// Width of one target feature; `fc` takes `target_layer_ids.len()` of them.
    pub target_hidden: usize,
    /// `fc.weight`, `[hidden][taps target_hidden]`.
    pub fc: Vec<f64>,
    pub hidden_norm: Vec<f64>,
    pub norm: Vec<f64>,
    pub layers: Vec<DraftLayer>,
    /// `candidate_selector.hidden_projection.weight`, `[selector_rank][hidden]`.
    pub sel_proj: Vec<f64>,
    /// `predecessor_codebook` and `successor_codebook`, `vocab` rows of `selector_rank`.
    pub pred: Box<dyn TableRows>,
    pub succ: Box<dyn TableRows>,
}

/// Each layer's context K (normalised, rotated) and V per position: `[layers][positions][kv_heads head_dim]`.
#[derive(Debug, Clone, Default)]
pub struct DraftCache {
    pub k: Vec<Vec<Vec<f64>>>,
    pub v: Vec<Vec<Vec<f64>>>,
}

impl DraftCache {
    /// Context positions held (the committed length `p`).
    pub fn len(&self) -> usize {
        self.k.first().map_or(0, Vec::len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `w x / rms(x)` (SpecForge `RMSNorm` with `weight_offset` 0).
fn rms(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), w.len());
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| w * v * r).collect()
}

/// [`rms`] over each head of `x`, every head with the same `[head_dim]` weight.
fn rms_heads(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    x.chunks(w.len()).flat_map(|h| rms(h, w, eps)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// One side of the block-local convolution over the block rows `x` (`[block][hidden]`) with the
/// coefficients projected from each row's sublayer input (`[block][side][tap][group]`).
pub fn conv(c: &Conv, s: &DraftSpec, x: &[f64], coef: &[f64], side: usize) -> Vec<f64> {
    let (h, k, g) = (s.hidden, s.conv_kernel, s.hidden / s.conv_group);
    let cw = 2 * k * g;
    assert!(side < 2 && x.len() == s.block * h && coef.len() == s.block * cw);
    let mut y = vec![0.0; x.len()];
    for (t, yt) in y.chunks_mut(h).enumerate() {
        for tap in 0..k.min(t + 1) {
            let d = &coef[t * cw + (side * k + tap) * g..][..g];
            let base = &c.base[(side * k + tap) * h..][..h];
            let xs = &x[(t - tap) * h..][..h];
            for (ch, ((o, b), xv)) in yt.iter_mut().zip(base).zip(xs).enumerate() {
                *o += (b + d[ch / s.conv_group]) * xv;
            }
        }
    }
    y
}

/// How many leading draft tokens a greedy verify accepts: the length of the common prefix of `path`
/// and the target's own tokens after the anchor.
pub fn accepted(path: &[u32], target: &[u32]) -> usize {
    path.iter().zip(target).take_while(|(a, b)| a == b).count()
}

/// The `k` largest values as `(index, value)`, largest first; equal values: lower index first.
pub fn top_k(v: &[f64], k: usize) -> Vec<(u32, f64)> {
    let mut i: Vec<usize> = (0..v.len()).collect();
    i.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
    i.truncate(k);
    i.into_iter().map(|j| (j as u32, v[j])).collect()
}

/// The greedy path through the candidate lattice (SpecForge `CandidateSelector.greedy_path`):
/// `g[e]` is `hidden_projection` of proposal row `e`, `cands[e]` its `(token, logit)` candidates.
pub fn walk(pred: &dyn TableRows, succ: &dyn TableRows, g: &[Vec<f64>], cands: &[Vec<(u32, f64)>], anchor: u32) -> Vec<u32> {
    assert_eq!(g.len(), cands.len());
    let mut prev = anchor;
    let mut path = Vec::with_capacity(cands.len());
    for (ge, c) in g.iter().zip(cands) {
        let ctx: Vec<f64> = pred.row(prev as usize).iter().zip(ge).map(|(a, b)| a * b).collect();
        let mut best = (f64::NEG_INFINITY, 0usize);
        for (i, (tok, logit)) in c.iter().enumerate() {
            let score = logit + dot(&succ.row(*tok as usize), &ctx);
            assert!(score.is_finite(), "selector score {score} for token {tok}");
            if score > best.0 {
                best = (score, i);
            }
        }
        prev = c[best.1].0;
        path.push(prev);
    }
    path
}

/// BF16 rows in memory, widened one row at a time (the selector codebooks).
#[derive(Debug)]
pub struct Bf16Rows {
    pub width: usize,
    pub data: Vec<u8>,
}

impl TableRows for Bf16Rows {
    fn row(&self, r: usize) -> Vec<f64> {
        bf16s(&self.data[r * self.width * 2..(r + 1) * self.width * 2])
    }
}

fn bf16s(b: &[u8]) -> Vec<f64> {
    b.as_chunks::<2>().0.iter().map(|c| f64::from(bf16_to_f32(u16::from_le_bytes(*c)))).collect()
}

fn tensor(set: &SafetensorsSet, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
    let t = set.tensor(name).ok_or_else(|| bad(format!("no tensor {name}")))?;
    if t.dtype != "BF16" || t.shape.iter().map(|&x| x as usize).ne(shape.iter().copied()) {
        return Err(bad(format!("{name}: {} {:?}, expected BF16 {shape:?}", t.dtype, t.shape)));
    }
    set.read(name, 1 << 30)
}

impl Draft {
    /// Reads a draft checkpoint directory (`config.json`, `model.safetensors`). Every tensor must be
    /// one this reference uses, BF16, with the shape the configuration implies.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let v: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?).map_err(|e| bad(format!("config.json: {e}")))?;
        let s = DraftSpec::from_value(&v)?;
        let set = SafetensorsSet::open(dir)?;
        let taps = s.target_layer_ids.len();
        let fc_in = set.tensor("fc.weight").and_then(|t| t.shape.get(1).copied()).ok_or_else(|| bad("no 2-D fc.weight".into()))? as usize;
        if fc_in == 0 || !fc_in.is_multiple_of(taps) {
            return Err(bad(format!("fc.weight input width {fc_in} is not a multiple of {taps} taps")));
        }
        let (h, hd, k, g) = (s.hidden, s.head_dim, s.conv_kernel, s.hidden / s.conv_group);
        let m = |name: &str, shape: &[usize]| -> Result<Vec<f64>> { Ok(bf16s(&tensor(&set, name, shape)?)) };
        let conv = |p: &str| -> Result<Conv> { Ok(Conv { base: m(&format!("{p}.base_kernel"), &[2, k, h])?, proj: m(&format!("{p}.kernel_projection.weight"), &[2 * k * g, h])? }) };
        let mut layers = Vec::with_capacity(s.layers);
        for i in 0..s.layers {
            let b = format!("layers.{i}");
            let a = |n: &str, shape: &[usize]| m(&format!("{b}.{n}"), shape);
            layers.push(DraftLayer {
                input_norm: a("input_layernorm.weight", &[h])?,
                post_norm: a("post_attention_layernorm.weight", &[h])?,
                q_proj: a("self_attn.q_proj.weight", &[s.heads * hd, h])?,
                k_proj: a("self_attn.k_proj.weight", &[s.kv_heads * hd, h])?,
                v_proj: a("self_attn.v_proj.weight", &[s.kv_heads * hd, h])?,
                o_proj: a("self_attn.o_proj.weight", &[h, s.heads * hd])?,
                q_norm: a("self_attn.q_norm.weight", &[hd])?,
                k_norm: a("self_attn.k_norm.weight", &[hd])?,
                gate: a("mlp.gate_proj.weight", &[s.inter, h])?,
                up: a("mlp.up_proj.weight", &[s.inter, h])?,
                down: a("mlp.down_proj.weight", &[h, s.inter])?,
                attn_conv: conv(&format!("{b}.attention_conv"))?,
                mlp_conv: conv(&format!("{b}.mlp_conv"))?,
            });
        }
        // 15 tensors per layer, fc, two norms and the selector's three: nothing else may be present.
        let expected = 15 * s.layers + 6;
        if set.len() != expected {
            return Err(bad(format!("{} tensors, expected {expected}", set.len())));
        }
        let rows = |n: &str| -> Result<Box<dyn TableRows>> { Ok(Box::new(Bf16Rows { width: s.selector_rank, data: tensor(&set, n, &[s.vocab, s.selector_rank])? })) };
        Ok(Draft {
            target_hidden: fc_in / taps,
            fc: m("fc.weight", &[h, fc_in])?,
            hidden_norm: m("hidden_norm.weight", &[h])?,
            norm: m("norm.weight", &[h])?,
            sel_proj: m("candidate_selector.hidden_projection.weight", &[s.selector_rank, h])?,
            pred: rows("candidate_selector.predecessor_codebook")?,
            succ: rows("candidate_selector.successor_codebook")?,
            layers,
            spec: s,
        })
    }

    pub fn new_cache(&self) -> DraftCache {
        DraftCache { k: vec![Vec::new(); self.spec.layers], v: vec![Vec::new(); self.spec.layers] }
    }

    /// `hidden_norm(fc feats)`: `feats` are the target features of `target_layer_ids` at one
    /// position, concatenated in that order.
    pub fn context(&self, feats: &[f64]) -> Vec<f64> {
        assert_eq!(feats.len(), self.spec.target_layer_ids.len() * self.target_hidden);
        rms(&matvec(&self.fc, feats, self.spec.hidden), &self.hidden_norm, self.spec.eps)
    }

    /// K (normalised per head, rotated at `pos`) and V of one row.
    fn kv(&self, l: &DraftLayer, x: &[f64], pos: usize) -> (Vec<f64>, Vec<f64>) {
        let s = &self.spec;
        let mut k = rms_heads(&matvec(&l.k_proj, x, s.kv_heads * s.head_dim), &l.k_norm, s.eps);
        for kh in k.chunks_mut(s.head_dim) {
            rope(kh, pos, s.head_dim, s.rope_theta);
        }
        (k, matvec(&l.v_proj, x, s.kv_heads * s.head_dim))
    }

    /// Every layer's K and V for context position `pos` from its target features (what
    /// [`Draft::push_context`] appends; independent across positions, so a long context can be
    /// filled in parallel).
    pub fn context_kv(&self, feats: &[f64], pos: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let ctx = self.context(feats);
        self.layers.iter().map(|l| self.kv(l, &ctx, pos)).unzip()
    }

    /// Appends the next context position (`cache.len()`) from its target features.
    pub fn push_context(&self, cache: &mut DraftCache, feats: &[f64]) {
        let (k, v) = self.context_kv(feats, cache.len());
        for (li, (k, v)) in k.into_iter().zip(v).enumerate() {
            cache.k[li].push(k);
            cache.v[li].push(v);
        }
    }

    /// The block's embedding rows from the target's `embed_tokens` rows of the anchor and the mask.
    pub fn block_embeds(&self, anchor: &[f64], mask: &[f64]) -> Vec<f64> {
        assert!(anchor.len() == self.spec.hidden && mask.len() == self.spec.hidden);
        let mut e = anchor.to_vec();
        for _ in 1..self.spec.block {
            e.extend_from_slice(mask);
        }
        e
    }

    /// Attention output rows (after `o_proj`) of the block rows `a` at positions `p..`.
    fn attend(&self, l: &DraftLayer, ck: &[Vec<f64>], cv: &[Vec<f64>], a: &[f64], p: usize) -> Vec<f64> {
        let s = &self.spec;
        let (h, hd) = (s.hidden, s.head_dim);
        let rows: Vec<(Vec<f64>, Vec<f64>)> = a.chunks(h).enumerate().map(|(t, r)| self.kv(l, r, p + t)).collect();
        let group = s.heads / s.kv_heads;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut out = Vec::with_capacity(a.len());
        for (t, r) in a.chunks(h).enumerate() {
            let mut q = rms_heads(&matvec(&l.q_proj, r, s.heads * hd), &l.q_norm, s.eps);
            for qh in q.chunks_mut(hd) {
                rope(qh, p + t, hd, s.rope_theta);
            }
            let lo = (p + t + 1).saturating_sub(s.window);
            let keys: Vec<(&[f64], &[f64])> = (lo..p).map(|j| (&ck[j][..], &cv[j][..])).chain(rows[..=t].iter().map(|(k, v)| (&k[..], &v[..]))).collect();
            let mut heads = vec![0.0; s.heads * hd];
            for (hh, dst) in heads.chunks_mut(hd).enumerate() {
                let (kh, qh) = (hh / group, &q[hh * hd..(hh + 1) * hd]);
                let sc: Vec<f64> = keys.iter().map(|(k, _)| dot(qh, &k[kh * hd..(kh + 1) * hd]) * scale).collect();
                let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
                let z: f64 = w.iter().sum();
                for ((_, v), wi) in keys.iter().zip(&w) {
                    dst.iter_mut().zip(&v[kh * hd..(kh + 1) * hd]).for_each(|(o, x)| *o += wi / z * x);
                }
            }
            out.extend(matvec(&l.o_proj, &heads, h));
        }
        out
    }

    /// The block's final hidden rows (`[block][hidden]`, after `norm`) at positions `p..p + block`,
    /// `p = cache.len()`; `embeds` from [`Draft::block_embeds`].
    pub fn block(&self, cache: &DraftCache, embeds: &[f64]) -> Vec<f64> {
        self.block_at(cache, cache.len(), embeds)
    }

    /// [`Draft::block`] at committed length `p`: only context positions `..p` of `cache` are read,
    /// so one cache filled to the end of a token stream serves every `p`.
    pub fn block_at(&self, cache: &DraftCache, p: usize, embeds: &[f64]) -> Vec<f64> {
        let s = &self.spec;
        assert!(p <= cache.len(), "committed length {p} beyond the {} cached positions", cache.len());
        let h = s.hidden;
        assert_eq!(embeds.len(), s.block * h);
        let cw = 2 * s.conv_kernel * (h / s.conv_group);
        let norm = |x: &[f64], w: &[f64]| -> Vec<f64> { x.chunks(h).flat_map(|r| rms(r, w, s.eps)).collect() };
        let coefs = |x: &[f64], c: &Conv| -> Vec<f64> { x.chunks(h).flat_map(|r| matvec(&c.proj, r, cw)).collect() };
        let mut x = embeds.to_vec();
        for (li, l) in self.layers.iter().enumerate() {
            let a = norm(&x, &l.input_norm);
            let coef = coefs(&a, &l.attn_conv);
            let o = self.attend(l, &cache.k[li], &cache.v[li], &conv(&l.attn_conv, s, &a, &coef, 0), p);
            x.iter_mut().zip(conv(&l.attn_conv, s, &o, &coef, 1)).for_each(|(x, o)| *x += o);
            let m = norm(&x, &l.post_norm);
            let coef = coefs(&m, &l.mlp_conv);
            let f: Vec<f64> = conv(&l.mlp_conv, s, &m, &coef, 0)
                .chunks(h)
                .flat_map(|r| {
                    let act: Vec<f64> = matvec(&l.gate, r, s.inter).iter().zip(matvec(&l.up, r, s.inter)).map(|(g, u)| silu(*g) * u).collect();
                    matvec(&l.down, &act, h)
                })
                .collect();
            x.iter_mut().zip(conv(&l.mlp_conv, s, &f, &coef, 1)).for_each(|(x, f)| *x += f);
        }
        norm(&x, &self.norm)
    }

    /// Candidates of rows `1..block` from the target's `lm_head` (`vocab` rows of `hidden`).
    pub fn candidates(&self, hidden: &[f64], lm_head: &dyn TableRows) -> Vec<Vec<(u32, f64)>> {
        let s = &self.spec;
        let rows: Vec<&[f64]> = hidden.chunks(s.hidden).skip(1).collect();
        let mut logits: Vec<Vec<f64>> = rows.iter().map(|_| Vec::with_capacity(s.vocab)).collect();
        for tok in 0..s.vocab {
            let w = lm_head.row(tok);
            for (r, lg) in rows.iter().zip(logits.iter_mut()) {
                lg.push(dot(&w, r));
            }
        }
        logits.iter().map(|lg| top_k(lg, s.top_k)).collect()
    }

    /// The draft tokens of the block: candidates, then the greedy walk from `anchor`.
    pub fn propose(&self, hidden: &[f64], lm_head: &dyn TableRows, anchor: u32) -> Vec<u32> {
        let s = &self.spec;
        let cands = self.candidates(hidden, lm_head);
        let g: Vec<Vec<f64>> = hidden.chunks(s.hidden).skip(1).map(|r| matvec(&self.sel_proj, r, s.selector_rank)).collect();
        walk(&*self.pred, &*self.succ, &g, &cands, anchor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::reference::DenseTable;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize, scale: f64) -> Vec<f64> {
            (0..n).map(|_| self.next() * scale).collect()
        }

        fn norm(&mut self, n: usize) -> Vec<f64> {
            (0..n).map(|_| 1.0 + 0.3 * self.next()).collect()
        }
    }

    fn spec(layers: usize) -> DraftSpec {
        DraftSpec {
            hidden: 16,
            layers,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            inter: 24,
            eps: 1e-6,
            rope_theta: 1e4,
            window: 12,
            block: 8,
            target_layer_ids: vec![1, 3],
            mask_token: 19,
            conv_kernel: 2,
            conv_group: 4,
            selector_rank: 3,
            top_k: 4,
            vocab: 20,
        }
    }

    /// Two target features of 8 values per position. `identity_conv`: both convolution sides pass
    /// their input through (base tap 0 = 1, everything else 0).
    fn draft(s: DraftSpec, seed: u64, identity_conv: bool) -> Draft {
        let mut r = Rng(seed);
        let (h, hd, k, g) = (s.hidden, s.head_dim, s.conv_kernel, s.hidden / s.conv_group);
        let conv = |r: &mut Rng| {
            if identity_conv {
                let mut base = vec![0.0; 2 * k * h];
                base[..h].fill(1.0);
                base[k * h..(k + 1) * h].fill(1.0);
                Conv { base, proj: vec![0.0; 2 * k * g * h] }
            } else {
                Conv { base: r.vec(2 * k * h, 1.0), proj: r.vec(2 * k * g * h, 0.3) }
            }
        };
        let mut layers = Vec::new();
        for _ in 0..s.layers {
            layers.push(DraftLayer {
                input_norm: r.norm(h),
                post_norm: r.norm(h),
                q_proj: r.vec(s.heads * hd * h, 0.5),
                k_proj: r.vec(s.kv_heads * hd * h, 0.5),
                v_proj: r.vec(s.kv_heads * hd * h, 0.5),
                o_proj: r.vec(h * s.heads * hd, 0.3),
                q_norm: r.norm(hd),
                k_norm: r.norm(hd),
                gate: r.vec(s.inter * h, 0.5),
                up: r.vec(s.inter * h, 0.5),
                down: r.vec(h * s.inter, 0.3),
                attn_conv: conv(&mut r),
                mlp_conv: conv(&mut r),
            });
        }
        let table = |r: &mut Rng, w: usize| -> Box<dyn TableRows> { Box::new(DenseTable { head_dim: w, data: r.vec(s.vocab * w, 1.0) }) };
        Draft {
            target_hidden: 8,
            fc: r.vec(h * 2 * 8, 0.5),
            hidden_norm: r.norm(h),
            norm: r.norm(h),
            sel_proj: r.vec(s.selector_rank * h, 0.5),
            pred: table(&mut r, s.selector_rank),
            succ: table(&mut r, s.selector_rank),
            layers,
            spec: s,
        }
    }

    fn run(d: &Draft, ctx: &[Vec<f64>], embeds: &[f64]) -> Vec<f64> {
        let mut c = d.new_cache();
        for f in ctx {
            d.push_context(&mut c, f);
        }
        d.block(&c, embeds)
    }

    #[test]
    fn conv_reads_only_the_left_neighbour_inside_the_block() {
        let s = spec(1);
        let d = draft(s.clone(), 1, false);
        let c = &d.layers[0].attn_conv;
        let (h, k, g) = (s.hidden, s.conv_kernel, s.hidden / s.conv_group);
        let mut r = Rng(9);
        let x = r.vec(s.block * h, 1.0);
        let coef = r.vec(s.block * 2 * k * g, 1.0);
        let y = conv(c, &s, &x, &coef, 1);
        for t in 0..s.block {
            for ch in 0..h {
                let w = |tap: usize| c.base[(k + tap) * h + ch] + coef[t * 2 * k * g + (k + tap) * g + ch / s.conv_group];
                let want = w(0) * x[t * h + ch] + if t > 0 { w(1) * x[(t - 1) * h + ch] } else { 0.0 };
                assert!((y[t * h + ch] - want).abs() < 1e-12, "row {t} channel {ch}");
            }
        }
        // The two sides have their own kernels and coefficients.
        assert_ne!(conv(c, &s, &x, &coef, 0), y);
    }

    #[test]
    fn block_rows_are_causal() {
        let s = spec(2);
        let d = draft(s.clone(), 2, false);
        let mut r = Rng(3);
        let ctx: Vec<Vec<f64>> = (0..5).map(|_| r.vec(16, 1.0)).collect();
        let e = r.vec(s.block * s.hidden, 1.0);
        let base = run(&d, &ctx, &e);
        let mut e2 = e.clone();
        e2[5 * s.hidden] += 0.5;
        let out = run(&d, &ctx, &e2);
        let h = s.hidden;
        assert_eq!(out[..5 * h], base[..5 * h]);
        for t in 5..s.block {
            assert_ne!(out[t * h..(t + 1) * h], base[t * h..(t + 1) * h], "row {t}");
        }
    }

    #[test]
    fn context_window_is_per_row() {
        // One layer and identity convolutions: a context position reaches only the rows that see it.
        let s = DraftSpec { window: 10, ..spec(1) };
        let d = draft(s.clone(), 4, true);
        let mut r = Rng(5);
        let p = 12;
        let ctx: Vec<Vec<f64>> = (0..p).map(|_| r.vec(16, 1.0)).collect();
        let e = r.vec(s.block * s.hidden, 1.0);
        let base = run(&d, &ctx, &e);
        let h = s.hidden;
        let changed = |j: usize| -> Vec<bool> {
            let mut c2 = ctx.clone();
            c2[j][0] += 0.5;
            let out = run(&d, &c2, &e);
            (0..s.block).map(|t| out[t * h..(t + 1) * h] != base[t * h..(t + 1) * h]).collect()
        };
        // Row t sees j >= p + t + 1 - window = 3 + t.
        assert_eq!(changed(2), [false; 8]);
        assert_eq!(changed(3), [true, false, false, false, false, false, false, false]);
        assert_eq!(changed(4), [true, true, false, false, false, false, false, false]);
        assert_eq!(changed(11), [true; 8]);
    }

    #[test]
    fn walk_starts_from_the_anchor_and_follows_its_picks() {
        fn t(v: &[f64]) -> DenseTable {
            DenseTable { head_dim: 1, data: v.to_vec() }
        }
        let (pred, succ) = (t(&[1.0, -1.0, 1.0, -1.0]), t(&[0.0, 0.0, 2.0, -2.0]));
        let g = vec![vec![1.0], vec![1.0]];
        let cands: Vec<Vec<(u32, f64)>> = vec![vec![(2, 0.5), (3, 0.6)], vec![(2, 0.0), (3, 0.0)]];
        // Anchor 0 (pred +1): row 1 scores 2.5 / -1.4 -> 2; from 2 (pred +1) row 2 scores 2 / -2 -> 2.
        assert_eq!(walk(&pred, &succ, &g, &cands, 0), [2, 2]);
        // Anchor 1 (pred -1): row 1 scores -1.5 / 2.6 -> 3; from 3 (pred -1) row 2 scores -2 / 2 -> 3.
        assert_eq!(walk(&pred, &succ, &g, &cands, 1), [3, 3]);
        // Without transitions the logits alone pick 3, whatever the anchor.
        assert_eq!(walk(&pred, &t(&[0.0; 4]), &g, &cands, 0), [3, 2]);
    }

    #[test]
    fn top_k_orders_ties_by_id() {
        let v = [1.0, 3.0, 3.0, 2.0, 3.0];
        assert_eq!(top_k(&v, 3), [(1, 3.0), (2, 3.0), (4, 3.0)]);
        assert_eq!(top_k(&v, 4)[3], (3, 2.0));
    }

    #[test]
    fn propose_is_deterministic_and_uses_rows_after_the_anchor() {
        let s = spec(2);
        let d = draft(s.clone(), 6, false);
        let mut r = Rng(7);
        let ctx: Vec<Vec<f64>> = (0..9).map(|_| r.vec(16, 1.0)).collect();
        let (anchor, mask) = (r.vec(s.hidden, 1.0), r.vec(s.hidden, 1.0));
        let hidden = run(&d, &ctx, &d.block_embeds(&anchor, &mask));
        let lm = DenseTable { head_dim: s.hidden, data: r.vec(s.vocab * s.hidden, 1.0) };
        let cands = d.candidates(&hidden, &lm);
        assert_eq!(cands.len(), s.block - 1);
        assert!(cands.iter().all(|c| c.len() == s.top_k && c.windows(2).all(|w| w[0].1 >= w[1].1)));
        let path = d.propose(&hidden, &lm, 5);
        assert_eq!(path.len(), s.block - 1);
        assert!(path.iter().zip(&cands).all(|(t, c)| c.iter().any(|(id, _)| id == t)));
        assert_eq!(path, d.propose(&hidden, &lm, 5));
    }

    /// Q4-11 step 1b: SpecForge `9d585d67` itself (`DFlash2DraftModel`, eager, float32) on a seeded
    /// two-layer draft, from the lab package's `tools/q4/q4_draft_oracle.py`: random weights under the
    /// release names, a window of 10 shorter than the first case's context, 2 convolution groups of 8
    /// channels. This reference, built from those weights, must give SpecForge's final hidden rows
    /// and top-k logits within float32 rounding, the same candidates and the same greedy path; every
    /// fixture tensor is one it reads.
    #[test]
    fn matches_specforge_fixture() {
        let v: Value = serde_json::from_str(include_str!("testdata/draft_oracle.json")).unwrap();
        let (c, att) = (&v["config"], &v["config"]["attention_configs"]["swa"]);
        let (sc, cv) = (&c["spec_config"], &c["conv_configs"]["conv"]);
        let n = |o: &Value| o.as_u64().unwrap() as usize;
        let s = DraftSpec {
            hidden: n(&c["hidden_size"]),
            layers: n(&c["num_hidden_layers"]),
            heads: n(&att["num_attention_heads"]),
            kv_heads: n(&att["num_key_value_heads"]),
            head_dim: n(&att["head_dim"]),
            inter: n(&c["mlp_configs"]["dense"]["intermediate_size"]),
            eps: c["norm_config"]["eps"].as_f64().unwrap(),
            rope_theta: c["rope_parameters"]["rope_theta"].as_f64().unwrap(),
            window: n(&att["sliding_window"]),
            block: n(&sc["block"]["block_size"]),
            target_layer_ids: sc["target_features"]["target_layer_ids"].as_array().unwrap().iter().map(n).collect(),
            mask_token: n(&sc["target_features"]["mask_token_id"]) as u32,
            conv_kernel: n(&cv["kernel_size"]),
            conv_group: n(&cv["group_size"]),
            selector_rank: n(&sc["selector_rank"]),
            top_k: n(&sc["selector_top_k"]),
            vocab: n(&c["vocab_size"]),
        };
        // Fixture options this reference does not read must be the ones it implements.
        assert_eq!((c["norm_config"]["weight_offset"].as_u64(), att["qk_norm_position"].as_str(), att["is_causal"].as_bool()), (Some(0), Some("before_rope"), Some(true)));
        assert_eq!((sc["output_multiplier"].as_f64(), &sc["final_logit_softcapping"], c["target_logit_transform"]["type"].as_str()), (Some(1.0), &Value::Null, Some("none")));
        let ws = v["weights"].as_object().unwrap();
        let used = std::cell::RefCell::new(std::collections::BTreeSet::new());
        let w = |name: &str, shape: &[usize]| -> Vec<f64> {
            let t = &ws[name];
            assert_eq!(t["shape"].as_array().unwrap().iter().map(n).collect::<Vec<_>>(), shape, "{name}");
            used.borrow_mut().insert(name.to_string());
            t["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
        };
        let (h, hd, k, g) = (s.hidden, s.head_dim, s.conv_kernel, s.hidden / s.conv_group);
        let th = n(&sc["target_features"]["hidden_size"]);
        let taps = s.target_layer_ids.len();
        let conv = |p: &str| Conv { base: w(&format!("{p}.base_kernel"), &[2, k, h]), proj: w(&format!("{p}.kernel_projection.weight"), &[2 * k * g, h]) };
        let layers = (0..s.layers)
            .map(|i| {
                let a = |nm: &str, shape: &[usize]| w(&format!("layers.{i}.{nm}"), shape);
                DraftLayer {
                    input_norm: a("input_layernorm.weight", &[h]),
                    post_norm: a("post_attention_layernorm.weight", &[h]),
                    q_proj: a("self_attn.q_proj.weight", &[s.heads * hd, h]),
                    k_proj: a("self_attn.k_proj.weight", &[s.kv_heads * hd, h]),
                    v_proj: a("self_attn.v_proj.weight", &[s.kv_heads * hd, h]),
                    o_proj: a("self_attn.o_proj.weight", &[h, s.heads * hd]),
                    q_norm: a("self_attn.q_norm.weight", &[hd]),
                    k_norm: a("self_attn.k_norm.weight", &[hd]),
                    gate: a("mlp.gate_proj.weight", &[s.inter, h]),
                    up: a("mlp.up_proj.weight", &[s.inter, h]),
                    down: a("mlp.down_proj.weight", &[h, s.inter]),
                    attn_conv: conv(&format!("layers.{i}.attention_conv")),
                    mlp_conv: conv(&format!("layers.{i}.mlp_conv")),
                }
            })
            .collect();
        let table = |nm: &str, width: usize| DenseTable { head_dim: width, data: w(nm, &[s.vocab, width]) };
        let d = Draft {
            target_hidden: th,
            fc: w("fc.weight", &[h, taps * th]),
            hidden_norm: w("hidden_norm.weight", &[h]),
            norm: w("norm.weight", &[h]),
            sel_proj: w("candidate_selector.hidden_projection.weight", &[s.selector_rank, h]),
            pred: Box::new(table("candidate_selector.predecessor_codebook", s.selector_rank)),
            succ: Box::new(table("candidate_selector.successor_codebook", s.selector_rank)),
            layers,
            spec: s.clone(),
        };
        let (emb, lm) = (table("embed_tokens.weight", h), table("lm_head.weight", h));
        assert_eq!(*used.borrow(), ws.keys().cloned().collect::<std::collections::BTreeSet<_>>());
        let fl = |x: &Value| -> Vec<f64> { x.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
        let cases = v["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 2);
        for case in cases {
            let (p, anchor) = (n(&case["p"]), n(&case["anchor"]) as u32);
            let feats = fl(&case["feats"]);
            assert_eq!(feats.len(), p * taps * th);
            let mut cache = d.new_cache();
            for f in feats.chunks(taps * th) {
                d.push_context(&mut cache, f);
            }
            let hidden = d.block(&cache, &d.block_embeds(&emb.row(anchor as usize), &emb.row(s.mask_token as usize)));
            let want = fl(&case["hidden"]);
            assert_eq!(hidden.len(), want.len());
            let dh = hidden.iter().zip(&want).map(|(a, b)| if a.is_finite() { (a - b).abs() / (1.0 + b.abs()) } else { f64::INFINITY }).fold(0.0, f64::max);
            assert!(dh < 1e-4, "p {p}: hidden differs by {dh:e}");
            let cands = d.candidates(&hidden, &lm);
            let (ids, logits) = (case["candidates"].as_array().unwrap(), case["logits"].as_array().unwrap());
            assert_eq!(cands.len(), ids.len());
            for (e, cr) in cands.iter().enumerate() {
                assert_eq!(cr.iter().map(|x| x.0 as usize).collect::<Vec<_>>(), ids[e].as_array().unwrap().iter().map(n).collect::<Vec<_>>(), "p {p} row {e}");
                for (x, y) in cr.iter().zip(fl(&logits[e])) {
                    assert!((x.1 - y).abs() < 1e-4 * (1.0 + y.abs()), "p {p} row {e}: logit {} vs {y}", x.1);
                }
            }
            let path: Vec<usize> = case["path"].as_array().unwrap().iter().map(n).collect();
            assert_eq!(d.propose(&hidden, &lm, anchor).iter().map(|&t| t as usize).collect::<Vec<_>>(), path, "p {p}");
        }
    }

    /// A cache filled past `p` gives the same block rows at `p` as a cache holding exactly `p`
    /// positions (later positions are never read), and the parallel-friendly `context_kv` is what
    /// `push_context` appends.
    #[test]
    fn block_at_reads_only_the_committed_prefix() {
        let s = DraftSpec { window: 10, ..spec(2) };
        let d = draft(s.clone(), 8, false);
        let mut r = Rng(11);
        let ctx: Vec<Vec<f64>> = (0..15).map(|_| r.vec(16, 1.0)).collect();
        let e = r.vec(s.block * s.hidden, 1.0);
        let mut full = d.new_cache();
        for f in &ctx {
            d.push_context(&mut full, f);
        }
        for p in [0, 1, 6, 12, 15] {
            assert_eq!(d.block_at(&full, p, &e), run(&d, &ctx[..p], &e), "p {p}");
        }
        let (k, v) = d.context_kv(&ctx[7], 7);
        assert!((0..s.layers).all(|l| full.k[l][7] == k[l] && full.v[l][7] == v[l]));
    }

    #[test]
    fn accepted_is_the_common_prefix() {
        assert_eq!(accepted(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(accepted(&[5, 2], &[1, 2]), 0);
        assert_eq!(accepted(&[1, 2, 3], &[1, 2]), 2);
        assert_eq!(accepted(&[7; 7], &[7; 9]), 7);
    }

    fn release_config() -> Value {
        json!({
            "architectures": ["DFlash2DraftModel"], "hidden_size": 2048, "num_hidden_layers": 5, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": 6144, "rms_norm_eps": 1e-6, "rope_theta": 10_000_000,
            "sliding_window": 2048, "use_sliding_window": true, "block_size": 8, "vocab_size": 248_320, "draft_vocab_size": 248_320,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
            "use_gemma_norm": false, "is_causal": true, "attention_bias": false, "hidden_act": "silu", "has_embed_tokens": false,
            "tie_word_embeddings": false, "partial_rotary_factor": 1.0, "is_neox_style": true,
            "rope_parameters": {"rope_theta": 10_000_000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
            "dflash_config": {
                "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "num_target_layers": null, "mask_token_id": 248_077,
                "attention_mode": "gqa", "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
                "output_multiplier": 1.0, "final_logit_softcapping": null, "projector_type": null, "attention_sink_bias": false,
                "attention_value_scale": null
            }
        })
    }

    /// The release config's ids reach the plan unshifted and are shifted once, by the style: the
    /// next-attention-input style reads visits `k + 1` (not `k`, not `k + 2`), the stream-mean
    /// style visits `k`; resolving leaves the parsed config ids as they were.
    #[test]
    fn release_taps_are_shifted_once() {
        let s = DraftSpec::from_value(&release_config()).unwrap();
        let raw = [19, 23, 27, 31, 35];
        let next = s.taps(TapStyle::NextAttnInput);
        assert_eq!(next.config_layer_ids, raw);
        assert_eq!(next.tap_layer_ids(), [20, 24, 28, 32, 36]);
        assert_eq!(s.taps(TapStyle::OutputStreamMean).tap_layer_ids(), raw);
        assert_eq!(s.target_layer_ids, [19, 23, 27, 31, 35]);
        // Feeding resolved ids back in as config ids is the doubled shift this guards against.
        let twice = DraftTaps { config_layer_ids: next.tap_layer_ids(), style: TapStyle::NextAttnInput };
        assert_eq!(twice.tap_layer_ids(), [21, 25, 29, 33, 37]);
    }

    #[test]
    fn release_config_parses_and_unimplemented_options_are_rejected() {
        let s = DraftSpec::from_value(&release_config()).unwrap();
        assert_eq!((s.hidden, s.layers, s.heads, s.kv_heads, s.head_dim, s.inter), (2048, 5, 16, 2, 128, 6144));
        assert_eq!((s.window, s.block, s.mask_token, s.conv_kernel, s.conv_group), (2048, 8, 248_077, 2, 16));
        assert_eq!((s.selector_rank, s.top_k, s.vocab), (256, 16, 248_320));
        assert_eq!(s.target_layer_ids, [19, 23, 27, 31, 35]);
        assert!((s.rope_theta - 1e7).abs() < 1e-3 && (s.eps - 1e-6).abs() < 1e-12);
        for (path, value) in [
            ("/use_gemma_norm", json!(true)),
            ("/is_causal", json!(false)),
            ("/has_embed_tokens", json!(true)),
            ("/partial_rotary_factor", json!(0.5)),
            ("/layer_types/2", json!("full_attention")),
            ("/num_key_value_heads", json!(3)),
            ("/block_size", json!(16)),
            ("/dflash_config/final_logit_softcapping", json!(30.0)),
            ("/dflash_config/output_multiplier", json!(2.0)),
            ("/dflash_config/attention_sink_bias", json!(true)),
            ("/dflash_config/target_layer_ids", json!([23, 19, 27, 31, 35])),
            ("/dflash_config/mask_token_id", json!(248_320)),
        ] {
            let mut v = release_config();
            *v.pointer_mut(path).unwrap() = value;
            assert!(DraftSpec::from_value(&v).is_err(), "{path}");
        }
    }
}
