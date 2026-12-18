// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The release checkpoint for the CPU reference (`astral qwen4-ref`): a quantisation-layer oracle
//! that runs [`super::model_ref`] on the real weights, one layer in memory at a time.
//!
//! BF16 and F32 tensors are widened to f64 exactly. ModelOpt NVFP4 experts are dequantised as
//! `e2m1(code) * e4m3(block scale) * weight_scale_2` (value 2i in the low nibble; `input_scale`
//! is not used: activations stay unquantised, the A16 profile), only for the experts the router
//! picks, cached per layer. PLE table rows are read on demand from the FP8 shards and scaled by
//! the table's `weight_scale`. The embedding and `lm_head` are read by rows. Nothing is rounded
//! to the engine's activation dtypes: differences from a GPU run measure the engine's numerics.

use super::config::{LayerKind, Qwen4Spec};
use super::gdn_ref::Gdn;
use super::loop_ref::{Ablation, LoopRef};
use super::model_ref::{embed_streams, final_hidden, forward_layers, Dims, ExpertSource, ExpertWeights, Layer, LayerOutputs, Mixer, ModelState, Moe};
use super::mtp_ref::Mtp;
use super::plan::ExecutionPlan;
use super::ple_hash::PleHash;
use super::qsa_ref::Qsa;
use super::reference::{GatedResidual, PleLayer, TableRows};
use super::weights::PREFIX;
use astral_core::{AstralError, Result};
use astral_loader::safetensors_set::SafetensorsSet;
use astral_quant::{bf16_to_f32, e2m1_value, e4m3fn_value, modelopt_nvfp4_scale2, quantize_modelopt_nvfp4};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("qwen4-ref: {m}"))
}

fn widen(dtype: &str, b: &[u8]) -> Result<Vec<f64>> {
    Ok(match dtype {
        "BF16" => b.as_chunks::<2>().0.iter().map(|c| f64::from(bf16_to_f32(u16::from_le_bytes(*c)))).collect(),
        "F32" => b.as_chunks::<4>().0.iter().map(|c| f64::from(f32::from_le_bytes(*c))).collect(),
        d => return Err(bad(format!("dtype {d} is not BF16 or F32"))),
    })
}

/// A ModelOpt NVFP4 matrix `[rows][k]` in f64: `w` packs two E2M1 codes per byte (value 2i in
/// the low nibble), `s` holds one E4M3 scale per 16 values, `s2` is `weight_scale_2`.
pub fn dequant_nvfp4(w: &[u8], s: &[u8], s2: f64, rows: usize, k: usize) -> Vec<f64> {
    assert!(k.is_multiple_of(16) && w.len() == rows * k / 2 && s.len() == rows * k / 16, "NVFP4 [{rows}][{k}]: {} weight, {} scale bytes", w.len(), s.len());
    (0..rows * k)
        .map(|j| {
            let code = if j % 2 == 0 { w[j / 2] & 0x0f } else { w[j / 2] >> 4 };
            f64::from(e2m1_value(code)) * f64::from(e4m3fn_value(s[j / 16])) * s2
        })
        .collect()
}

fn nvfp4(set: &SafetensorsSet, base: &str, rows: usize, k: usize) -> Result<Vec<f64>> {
    let w = set.read(&format!("{base}.weight"), 1 << 30)?;
    let s = set.read(&format!("{base}.weight_scale"), 1 << 28)?;
    let s2 = set.read(&format!("{base}.weight_scale_2"), 16)?;
    if w.len() != rows * k / 2 || s.len() != rows * k / 16 || s2.len() != 4 {
        return Err(bad(format!("{base}: {} weight, {} scale, {} scale_2 bytes for [{rows}][{k}]", w.len(), s.len(), s2.len())));
    }
    Ok(dequant_nvfp4(&w, &s, f64::from(f32::from_le_bytes([s2[0], s2[1], s2[2], s2[3]])), rows, k))
}

struct Nvfp4Experts {
    set: Arc<SafetensorsSet>,
    base: String,
    inter: usize,
    hidden: usize,
    cache: Mutex<HashMap<usize, Arc<ExpertWeights>>>,
}

impl std::fmt::Debug for Nvfp4Experts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Nvfp4Experts").field("base", &self.base).field("inter", &self.inter).field("hidden", &self.hidden).finish_non_exhaustive()
    }
}

impl ExpertSource for Nvfp4Experts {
    fn expert(&self, e: usize) -> Arc<ExpertWeights> {
        if let Some(x) = self.cache.lock().unwrap().get(&e) {
            return x.clone();
        }
        let load = || -> Result<ExpertWeights> {
            let b = format!("{}.{e}", self.base);
            let mut gate_up = nvfp4(&self.set, &format!("{b}.gate_proj"), self.inter, self.hidden)?;
            gate_up.extend(nvfp4(&self.set, &format!("{b}.up_proj"), self.inter, self.hidden)?);
            Ok((gate_up, nvfp4(&self.set, &format!("{b}.down_proj"), self.hidden, self.inter)?))
        };
        let x = Arc::new(load().unwrap_or_else(|err| panic!("expert {e} of {}: {err}", self.base)));
        self.cache.lock().unwrap().insert(e, x.clone());
        x
    }
}

struct Fp8Table {
    set: Arc<SafetensorsSet>,
    base: String,
    rows_per_part: usize,
    head_dim: usize,
    scale: f64,
}

impl std::fmt::Debug for Fp8Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fp8Table").field("base", &self.base).field("rows_per_part", &self.rows_per_part).field("scale", &self.scale).finish_non_exhaustive()
    }
}

impl TableRows for Fp8Table {
    fn row(&self, r: usize) -> Vec<f64> {
        let mut b = vec![0u8; self.head_dim];
        let name = format!("{}.shard_{}.weight", self.base, r / self.rows_per_part);
        self.set.read_range(&name, ((r % self.rows_per_part) * self.head_dim) as u64, &mut b).unwrap_or_else(|err| panic!("PLE row {r}: {err}"));
        b.iter().map(|&x| f64::from(e4m3fn_value(x)) * self.scale).collect()
    }
}

/// The result of [`Checkpoint::forward`].
#[derive(Debug, Clone)]
pub struct RefRun {
    /// `[tokens][vocab]`.
    pub logits: Vec<f64>,
    /// RMS of each layer's (or visit's) output streams, per token: `[layers][tokens]`.
    pub layer_rms: Vec<Vec<f64>>,
    /// Each layer's output streams, `[layers][tokens * streams * hidden]`.
    pub layer_out: Vec<Vec<f64>>,
    /// Kept positions per QSA layer (layer index, or visit index for a looped run; per token).
    pub kept: Vec<(usize, Vec<Vec<usize>>)>,
}

pub struct Checkpoint {
    pub spec: Qwen4Spec,
    /// Negative control: run without the PLE layer.
    pub no_ple: bool,
    set: Arc<SafetensorsSet>,
}

impl Checkpoint {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        Ok(Checkpoint { spec: Qwen4Spec::from_file(dir.join("config.json"))?, no_ple: false, set: Arc::new(SafetensorsSet::open(dir)?) })
    }

    fn t(&self, name: &str) -> Result<Vec<f64>> {
        let dt = self.set.tensor(name).ok_or_else(|| bad(format!("no tensor {name}")))?.dtype.clone();
        widen(&dt, &self.set.read(name, 1 << 30)?)
    }

    fn m(&self, suffix: &str) -> Result<Vec<f64>> {
        self.t(&format!("{PREFIX}{suffix}"))
    }

    fn i64s(&self, suffix: &str) -> Result<Vec<i64>> {
        let name = format!("{PREFIX}{suffix}");
        let b = self.set.read(&name, 1 << 16)?;
        Ok(b.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect())
    }

    fn hc(&self, base: &str, inject: bool) -> Result<GatedResidual> {
        let s = &self.spec;
        Ok(GatedResidual {
            streams: s.hc.streams as usize,
            hidden: s.hidden as usize,
            lowrank: s.hc.lowrank as usize,
            eps: s.rms_eps,
            norm: self.m(&format!("{base}.hc_norm.weight"))?,
            down: self.m(&format!("{base}.input_mix_weight_down.weight"))?,
            up: self.m(&format!("{base}.input_mix_weight_up.weight"))?,
            inject: if inject { Some(self.m(&format!("{base}.block_inject_weight.weight"))?) } else { None },
        })
    }

    /// Layer `li` with its non-expert weights in memory and its experts on demand.
    pub fn layer(&self, li: usize) -> Result<Layer> {
        let s = &self.spec;
        let (h, b) = (s.hidden as usize, format!("layers.{li}"));
        let mixer = match s.layers[li] {
            LayerKind::Gdn => {
                let g = &s.gdn;
                let a = format!("{b}.linear_attn");
                Mixer::Gdn(Gdn {
                    hidden: h,
                    key_heads: g.key_heads as usize,
                    value_heads: g.value_heads as usize,
                    key_dim: g.key_dim as usize,
                    value_dim: g.value_dim as usize,
                    kernel: g.conv_kernel as usize,
                    eps: s.rms_eps,
                    gate: g.output_gate,
                    in_qkv: self.m(&format!("{a}.in_proj_qkv.weight"))?,
                    in_z: self.m(&format!("{a}.in_proj_z.weight"))?,
                    in_b: self.m(&format!("{a}.in_proj_b.weight"))?,
                    in_a: self.m(&format!("{a}.in_proj_a.weight"))?,
                    conv: self.m(&format!("{a}.conv1d.weight"))?,
                    dt_bias: self.m(&format!("{a}.dt_bias"))?,
                    a_log: self.m(&format!("{a}.A_log"))?,
                    norm: self.m(&format!("{a}.norm.weight"))?,
                    out: self.m(&format!("{a}.out_proj.weight"))?,
                })
            }
            LayerKind::Qsa => {
                let q = &s.qsa;
                if q.index_kv_heads != 1 {
                    return Err(bad(format!("{} indexer key heads; the reference takes 1", q.index_kv_heads)));
                }
                let a = format!("{b}.self_attn");
                Mixer::Qsa(Qsa {
                    hidden: h,
                    heads: q.heads as usize,
                    kv_heads: q.kv_heads as usize,
                    head_dim: q.head_dim as usize,
                    rotary_dim: q.rotary_dim as usize,
                    rope_theta: q.rope_theta,
                    eps: s.rms_eps,
                    index_heads: q.index_heads as usize,
                    index_dim: q.index_head_dim as usize,
                    compress: q.compress as usize,
                    budget: q.budget as usize,
                    q_proj: self.m(&format!("{a}.q_proj.weight"))?,
                    k_proj: self.m(&format!("{a}.k_proj.weight"))?,
                    v_proj: self.m(&format!("{a}.v_proj.weight"))?,
                    o_proj: self.m(&format!("{a}.o_proj.weight"))?,
                    q_norm: self.m(&format!("{a}.q_norm.weight"))?,
                    k_norm: self.m(&format!("{a}.k_norm.weight"))?,
                    index_qk: self.m(&format!("{a}.indexer.index_qk_proj.weight"))?,
                    index_q_norm: self.m(&format!("{a}.indexer.q_layernorm.weight"))?,
                    index_k_norm: self.m(&format!("{a}.indexer.k_layernorm.weight"))?,
                })
            }
        };
        let ple = if !self.no_ple && li as u32 == s.ple.layer {
            let p = &s.ple;
            let e = format!("{b}.ple.ple_embedding");
            let hash = PleHash {
                ngram: p.ngram as usize,
                heads_per_ngram: p.heads_per_ngram as usize,
                eos: i64::from(s.eos.first().copied().ok_or_else(|| bad("no eos_token_id".into()))?),
                multipliers: self.i64s(&format!("{e}.layer_multipliers"))?,
                head_sizes: self.i64s(&format!("{e}.ngram_heads_vocab_sizes"))?,
                head_offsets: self.i64s(&format!("{e}.ngram_heads_offsets"))?,
            };
            let shard0 = format!("{PREFIX}{e}.ngram_embedding.shard_0.weight");
            let t0 = self.set.tensor(&shard0).ok_or_else(|| bad(format!("no tensor {shard0}")))?;
            if t0.dtype != "F8_E4M3" {
                return Err(bad(format!("{shard0}: {} (the reference reads the FP8 table)", t0.dtype)));
            }
            let head_dim = p.head_dim() as usize;
            let scale = self.m(&format!("{e}.ngram_embedding.weight_scale"))?;
            let rows_total = p.parts as u64 * t0.shape[0];
            let problems = hash.problems(u64::from(s.vocab), rows_total, p.vocab_divisible_by);
            if !problems.is_empty() {
                return Err(bad(format!("PLE hash constants: {problems:?}")));
            }
            Some(PleLayer {
                streams: s.hc.streams as usize,
                hidden: h,
                eps: s.rms_eps,
                hash,
                head_dim,
                table: Arc::new(Fp8Table { set: self.set.clone(), base: format!("{PREFIX}{e}.ngram_embedding"), rows_per_part: t0.shape[0] as usize, head_dim, scale: scale[0] }),
                key_proj: self.m(&format!("{b}.ple.key_proj.weight"))?,
                value_proj: self.m(&format!("{b}.ple.value_proj.weight"))?,
                norm_key: self.m(&format!("{b}.ple.norm_key.weight"))?,
                norm_query: self.m(&format!("{b}.ple.norm_query.weight"))?,
                norm_conv: self.m(&format!("{b}.ple.norm_conv.weight"))?,
                conv: self.m(&format!("{b}.ple.conv1d.weight"))?,
                kernel: p.conv_kernel as usize,
                dilation: p.dilation as usize,
            })
        } else {
            None
        };
        let mlp = format!("{b}.mlp");
        if self.set.tensor(&format!("{PREFIX}{mlp}.experts.0.gate_proj.weight")).is_none() {
            return Err(bad(format!("{mlp}: no NVFP4 per-expert tensors (the reference reads the ModelOpt release)")));
        }
        let m = &s.moe;
        let moe = Moe {
            experts: m.experts as usize,
            top_k: m.top_k as usize,
            inter: m.inter as usize,
            norm_topk_prob: m.norm_topk_prob,
            router: self.m(&format!("{mlp}.gate.weight"))?,
            weights: Arc::new(Nvfp4Experts { set: self.set.clone(), base: format!("{PREFIX}{mlp}.experts"), inter: m.inter as usize, hidden: h, cache: Mutex::new(HashMap::new()) }),
            shared_inter: m.shared_inter as usize,
            shared_gate_proj: self.m(&format!("{mlp}.shared_expert.gate_proj.weight"))?,
            shared_up: self.m(&format!("{mlp}.shared_expert.up_proj.weight"))?,
            shared_down: self.m(&format!("{mlp}.shared_expert.down_proj.weight"))?,
            shared_gate: self.m(&format!("{mlp}.shared_expert_gate.weight"))?,
        };
        Ok(Layer { ple, attn_hc: self.hc(&format!("{b}.attn_hyper_connection"), true)?, mixer, mlp_hc: self.hc(&format!("{b}.mlp_hyper_connection"), true)?, moe })
    }

    fn dims(&self) -> Dims {
        Dims { streams: self.spec.hc.streams as usize, hidden: self.spec.hidden as usize }
    }

    /// Each token's embedding row repeated into every stream, `[tokens][streams * hidden]`.
    fn input_streams(&self, tokens: &[i64]) -> Result<Vec<f64>> {
        let s = &self.spec;
        let (h, v) = (s.hidden as usize, s.vocab as usize);
        let d = self.dims();
        let emb = format!("{PREFIX}embed_tokens.weight");
        let mut rows = Vec::with_capacity(tokens.len() * h);
        for &t in tokens {
            let t = usize::try_from(t).ok().filter(|&t| t < v).ok_or_else(|| bad(format!("token {t} outside the vocabulary")))?;
            let mut b = vec![0u8; 2 * h];
            self.set.read_range(&emb, (t * 2 * h) as u64, &mut b)?;
            rows.extend(widen("BF16", &b)?);
        }
        Ok(embed_streams(&rows, d))
    }

    /// Logits from the final streams `x`, with each output's RMS per token and the kept positions.
    fn finish(&self, x: &[f64], tokens: &[i64], (outs, kept): LayerOutputs) -> Result<RefRun> {
        let s = &self.spec;
        let (h, v) = (s.hidden as usize, s.vocab as usize);
        let d = self.dims();
        let hid = final_hidden(&self.hc("hyper_connection_mixer", false)?, x);
        let t = tokens.len();
        let mut logits = vec![0.0; t * v];
        let chunk = 4096usize;
        let mut buf = vec![0u8; chunk * 2 * h];
        for r0 in (0..v).step_by(chunk) {
            let nr = chunk.min(v - r0);
            self.set.read_range("lm_head.weight", (r0 * 2 * h) as u64, &mut buf[..nr * 2 * h])?;
            let w = widen("BF16", &buf[..nr * 2 * h])?;
            for (ri, wr) in w.chunks(h).enumerate() {
                for (ti, ht) in hid.chunks(h).enumerate() {
                    logits[ti * v + r0 + ri] = wr.iter().zip(ht).map(|(a, b)| a * b).sum();
                }
            }
        }
        let c = d.streams * h;
        let layer_rms = outs.iter().map(|o| o.chunks(c).map(|xt| (xt.iter().map(|a| a * a).sum::<f64>() / c as f64).sqrt()).collect()).collect();
        let kept = kept.into_iter().enumerate().filter_map(|(i, k)| k.map(|k| (i, k))).collect();
        Ok(RefRun { logits, layer_rms, layer_out: outs, kept })
    }

    /// Logits of every position of `tokens` (one request from position 0), reporting each layer to `progress`.
    pub fn forward(&self, tokens: &[i64], mut progress: impl FnMut(usize)) -> Result<RefRun> {
        let n = self.spec.layers.len();
        let mut x = self.input_streams(tokens)?;
        let mut st = ModelState::new(n);
        let r = forward_layers(
            |i| {
                progress(i);
                self.layer(i).map(Cow::Owned)
            },
            n,
            self.dims(),
            &mut st,
            &mut x,
            tokens,
        )?;
        self.finish(&x, tokens, r)
    }

    /// LQ-R00: the same through the looped plan `plan` of `lr` (see [`LoopRef::run`]); `layer_out`,
    /// `layer_rms` and `kept` are per visit. `progress` gets the weight layer of each visit.
    pub fn forward_looped(&self, lr: &LoopRef, plan: &ExecutionPlan, ablation: Ablation, tokens: &[i64], mut progress: impl FnMut(usize)) -> Result<RefRun> {
        plan.check(&self.spec).map_err(bad)?;
        let mut x = self.input_streams(tokens)?;
        let mut st = ModelState::new(plan.visits.len());
        let r = lr.run(
            plan,
            |i| {
                progress(i);
                self.layer(i).map(Cow::Owned)
            },
            self.dims(),
            &mut st,
            &mut x,
            tokens,
            ablation,
        )?;
        self.finish(&x, tokens, r)
    }

    /// Layer `li` alone over the input streams `x` (`[tokens][streams * hidden]`, updated in place) from
    /// an empty state, the tokens at positions 0.. (the layer-isolated oracle of a GPU dump). Returns
    /// a QSA layer's kept positions per token.
    pub fn forward_layer(&self, li: usize, x: &mut [f64], tokens: &[i64]) -> Result<Option<Vec<Vec<usize>>>> {
        let s = &self.spec;
        if li >= s.layers.len() || x.len() != tokens.len() * (s.hc.streams * s.hidden) as usize {
            return Err(bad(format!("forward_layer: layer {li}, {} values for {} tokens", x.len(), tokens.len())));
        }
        let d = Dims { streams: s.hc.streams as usize, hidden: s.hidden as usize };
        let mut st = ModelState::new(1);
        let (_, mut kept) = forward_layers(|_| self.layer(li).map(Cow::Owned), 1, d, &mut st, x, tokens)?;
        Ok(kept.pop().flatten())
    }
}

/// Q4-13M: how the CPU reference reads the MTP block's routed experts (BF16 in the release).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpExperts {
    /// The released BF16 values.
    Bf16,
    /// Quantised as the GPU session loads them ([`quantize_modelopt_nvfp4`], one factor per expert and projection,
    /// gate and up sharing theirs), then dequantised as the release's NVFP4 experts are.
    Nvfp4,
}

/// The MTP block's fused BF16 experts (`experts.gate_up_proj` `[experts][2 inter][hidden]`, `experts.down_proj`
/// `[experts][hidden][inter]`), read one expert at a time and cached.
struct FusedExperts {
    set: Arc<SafetensorsSet>,
    base: String,
    inter: usize,
    hidden: usize,
    mode: MtpExperts,
    cache: Mutex<HashMap<usize, Arc<ExpertWeights>>>,
}

impl std::fmt::Debug for FusedExperts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedExperts").field("base", &self.base).field("mode", &self.mode).finish_non_exhaustive()
    }
}

/// Q4-13M: expert `e` of a fused BF16 tensor `name` (`[experts][rows][k]`) as f32, exactly.
pub fn fused_expert_f32(set: &SafetensorsSet, name: &str, e: usize, rows: usize, k: usize) -> Result<Vec<f32>> {
    let mut b = vec![0u8; rows * k * 2];
    set.read_range(name, (e * rows * k * 2) as u64, &mut b)?;
    Ok(b.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect())
}

/// Q4-13M: the NVFP4 form of an MTP expert matrix as the GPU loads it: its own factor from its largest magnitude.
pub fn mtp_expert_nvfp4(x: &[f32], rows: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>, f32)> {
    let s2 = modelopt_nvfp4_scale2(x.iter().fold(0f32, |m, v| m.max(v.abs())));
    let (w, s) = quantize_modelopt_nvfp4(x, rows, k, s2)?;
    Ok((w, s, s2))
}

impl ExpertSource for FusedExperts {
    fn expert(&self, e: usize) -> Arc<ExpertWeights> {
        if let Some(x) = self.cache.lock().unwrap().get(&e) {
            return x.clone();
        }
        let (i, h) = (self.inter, self.hidden);
        let load = || -> Result<ExpertWeights> {
            let gu = fused_expert_f32(&self.set, &format!("{}.gate_up_proj", self.base), e, 2 * i, h)?;
            let dn = fused_expert_f32(&self.set, &format!("{}.down_proj", self.base), e, h, i)?;
            Ok(match self.mode {
                MtpExperts::Bf16 => (gu.iter().map(|&v| f64::from(v)).collect(), dn.iter().map(|&v| f64::from(v)).collect()),
                MtpExperts::Nvfp4 => {
                    let (w, s, s2) = mtp_expert_nvfp4(&gu, 2 * i, h)?;
                    let (w2, s3, s4) = mtp_expert_nvfp4(&dn, h, i)?;
                    (dequant_nvfp4(&w, &s, f64::from(s2), 2 * i, h), dequant_nvfp4(&w2, &s3, f64::from(s4), h, i))
                }
            })
        };
        let x = Arc::new(load().unwrap_or_else(|err| panic!("MTP expert {e} of {}: {err}", self.base)));
        self.cache.lock().unwrap().insert(e, x.clone());
        x
    }
}

impl Checkpoint {
    /// Q4-13M: the MTP block (`mtp.*`), its experts read as `experts`.
    pub fn mtp(&self, experts: MtpExperts) -> Result<Mtp> {
        let s = &self.spec;
        let (h, st) = (s.hidden as usize, s.hc.streams as usize);
        let t = |n: &str| self.t(&format!("mtp.{n}"));
        let hc = |base: &str, inject: bool| -> Result<GatedResidual> {
            Ok(GatedResidual {
                streams: st,
                hidden: h,
                lowrank: s.hc.lowrank as usize,
                eps: s.rms_eps,
                norm: t(&format!("{base}.hc_norm.weight"))?,
                down: t(&format!("{base}.input_mix_weight_down.weight"))?,
                up: t(&format!("{base}.input_mix_weight_up.weight"))?,
                inject: if inject { Some(t(&format!("{base}.block_inject_weight.weight"))?) } else { None },
            })
        };
        let q = &s.qsa;
        let a = "layers.0.self_attn";
        let mixer = Mixer::Qsa(Qsa {
            hidden: h,
            heads: q.heads as usize,
            kv_heads: q.kv_heads as usize,
            head_dim: q.head_dim as usize,
            rotary_dim: q.rotary_dim as usize,
            rope_theta: q.rope_theta,
            eps: s.rms_eps,
            index_heads: q.index_heads as usize,
            index_dim: q.index_head_dim as usize,
            compress: q.compress as usize,
            budget: q.budget as usize,
            q_proj: t(&format!("{a}.q_proj.weight"))?,
            k_proj: t(&format!("{a}.k_proj.weight"))?,
            v_proj: t(&format!("{a}.v_proj.weight"))?,
            o_proj: t(&format!("{a}.o_proj.weight"))?,
            q_norm: t(&format!("{a}.q_norm.weight"))?,
            k_norm: t(&format!("{a}.k_norm.weight"))?,
            index_qk: t(&format!("{a}.indexer.index_qk_proj.weight"))?,
            index_q_norm: t(&format!("{a}.indexer.q_layernorm.weight"))?,
            index_k_norm: t(&format!("{a}.indexer.k_layernorm.weight"))?,
        });
        let m = &s.moe;
        let mlp = "layers.0.mlp";
        let moe = Moe {
            experts: m.experts as usize,
            top_k: m.top_k as usize,
            inter: m.inter as usize,
            norm_topk_prob: m.norm_topk_prob,
            router: t(&format!("{mlp}.gate.weight"))?,
            weights: Arc::new(FusedExperts { set: self.set.clone(), base: format!("mtp.{mlp}.experts"), inter: m.inter as usize, hidden: h, mode: experts, cache: Mutex::new(HashMap::new()) }),
            shared_inter: m.shared_inter as usize,
            shared_gate_proj: t(&format!("{mlp}.shared_expert.gate_proj.weight"))?,
            shared_up: t(&format!("{mlp}.shared_expert.up_proj.weight"))?,
            shared_down: t(&format!("{mlp}.shared_expert.down_proj.weight"))?,
            shared_gate: t(&format!("{mlp}.shared_expert_gate.weight"))?,
        };
        let layer = Layer { ple: None, attn_hc: hc("layers.0.attn_hyper_connection", true)?, mixer, mlp_hc: hc("layers.0.mlp_hyper_connection", true)?, moe };
        Ok(Mtp {
            dims: self.dims(),
            eps: s.rms_eps,
            enorm: t("pre_fc_norm_embedding.weight")?,
            hnorm: t("pre_fc_norm_hidden.weight")?,
            fc_e: t("fc_embedding.weight")?,
            fc_h: t("fc_hidden.weight")?,
            layer,
            head: hc("hyper_connection_mixer", false)?,
        })
    }

    /// Q4-13M: the raw embedding rows of `tokens`, `[tokens][hidden]`.
    pub fn embed_rows(&self, tokens: &[i64]) -> Result<Vec<f64>> {
        let s = &self.spec;
        let (h, v) = (s.hidden as usize, s.vocab as usize);
        let emb = format!("{PREFIX}embed_tokens.weight");
        let mut rows = Vec::with_capacity(tokens.len() * h);
        let mut b = vec![0u8; 2 * h];
        for &t in tokens {
            let t = usize::try_from(t).ok().filter(|&t| t < v).ok_or_else(|| bad(format!("token {t} outside the vocabulary")))?;
            self.set.read_range(&emb, (t * 2 * h) as u64, &mut b)?;
            rows.extend(widen("BF16", &b)?);
        }
        Ok(rows)
    }

    /// Q4-13M: `lm_head` of hidden rows `[rows][hidden]`, `[rows][vocab]`.
    pub fn lm_head_logits(&self, hid: &[f64]) -> Result<Vec<f64>> {
        let s = &self.spec;
        let (h, v) = (s.hidden as usize, s.vocab as usize);
        let t = hid.len() / h;
        let mut logits = vec![0.0; t * v];
        let chunk = 4096usize;
        let mut buf = vec![0u8; chunk * 2 * h];
        for r0 in (0..v).step_by(chunk) {
            let nr = chunk.min(v - r0);
            self.set.read_range("lm_head.weight", (r0 * 2 * h) as u64, &mut buf[..nr * 2 * h])?;
            let w = widen("BF16", &buf[..nr * 2 * h])?;
            for (ri, wr) in w.chunks(h).enumerate() {
                for (ti, ht) in hid.chunks(h).enumerate() {
                    logits[ti * v + r0 + ri] = wr.iter().zip(ht).map(|(a, b)| a * b).sum();
                }
            }
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_nibble_order_and_scales() {
        // Row 0: codes 1, 2 (0.5, 1.0) in byte 0x21, then -0.5 (code 9) and 6.0 (code 7); row 1 all 3.0 (code 5).
        let mut w = vec![0u8; 16];
        w[0] = 0x21;
        w[1] = 0x79;
        w[8..].fill(0x55);
        // Block scales: E4M3 0x38 = 1.0 for row 0, 0x40 = 2.0 for row 1.
        let s = [0x38, 0x40];
        let x = dequant_nvfp4(&w, &s, 0.25, 2, 16);
        assert_eq!(&x[..4], &[0.125, 0.25, -0.125, 1.5]);
        assert!(x[4..16].iter().all(|&v| v == 0.0));
        assert!(x[16..].iter().all(|&v| v == 1.5));
        // Swapping the nibble order would put 1.0 first: the release packs value 2i low.
        assert_ne!(x[0], 0.25);
    }
}
