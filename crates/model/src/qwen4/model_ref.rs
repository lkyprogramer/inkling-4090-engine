// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! CPU reference (f64) for the whole Qwen4 text model (Q4-08 oracle): embedding into every stream,
//! per layer [PLE] -> gated residual -> GDN or QSA -> inject -> gated residual -> MoE -> inject,
//! the final mixer and `lm_head`, transcribed from transformers `Qwen4MoeForCausalLM` (4906c77).
//!
//! The MoE (`Qwen4MoeTextSparseMoeBlock`): softmax over all router logits, the top-k experts by
//! probability (ties: lower expert), renormalised when `norm_topk_prob`; each expert is a SwiGLU
//! with fused `[gate | up]` rows; the shared expert's SwiGLU is scaled by
//! `sigmoid(shared_expert_gate . x)` and added.

use super::gdn_ref::{Gdn, GdnState};
use super::qsa_ref::{Qsa, QsaState};
use super::reference::{inject, matvec, sigmoid, silu, GatedResidual, PleLayer, PleState};
use astral_core::Result;
use std::borrow::Cow;
use std::sync::Arc;

/// One expert: `[gate inter | up inter][hidden]` and `[hidden][inter]`.
pub type ExpertWeights = (Vec<f64>, Vec<f64>);

/// Routed expert weights: in memory for fixtures, dequantised on demand for a real checkpoint.
pub trait ExpertSource: std::fmt::Debug + Send + Sync {
    /// Expert `e`: `[gate inter | up inter][hidden]` and `[hidden][inter]`.
    fn expert(&self, e: usize) -> Arc<ExpertWeights>;
}

/// All experts in two arrays (`experts.gate_up_proj`, `experts.down_proj`).
#[derive(Debug, Clone)]
pub struct DenseExperts {
    pub inter: usize,
    pub hidden: usize,
    /// `[experts][gate inter | up inter][hidden]`.
    pub gate_up: Vec<f64>,
    /// `[experts][hidden][inter]`.
    pub down: Vec<f64>,
}

impl ExpertSource for DenseExperts {
    fn expert(&self, e: usize) -> Arc<ExpertWeights> {
        let (i, h) = (self.inter, self.hidden);
        Arc::new((self.gate_up[e * 2 * i * h..(e + 1) * 2 * i * h].to_vec(), self.down[e * h * i..(e + 1) * h * i].to_vec()))
    }
}

#[derive(Debug, Clone)]
pub struct Moe {
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub norm_topk_prob: bool,
    /// `gate.weight`, `[experts][hidden]`.
    pub router: Vec<f64>,
    pub weights: Arc<dyn ExpertSource>,
    pub shared_inter: usize,
    pub shared_gate_proj: Vec<f64>,
    pub shared_up: Vec<f64>,
    pub shared_down: Vec<f64>,
    /// `shared_expert_gate.weight`, `[hidden]`.
    pub shared_gate: Vec<f64>,
}

thread_local! {
    /// LQ-R02b: when `Some`, [`Moe::route`] appends each call's router logits (`experts` values) here, so that a
    /// reference run can be compared expert by expert with the GPU's ([`start_route_dump`], [`take_route_dump`]).
    static ROUTE_DUMP: std::cell::RefCell<Option<Vec<f64>>> = const { std::cell::RefCell::new(None) };
}

/// LQ-R02b: collect the router logits of every [`Moe::route`] call on this thread from now on.
pub fn start_route_dump() {
    ROUTE_DUMP.with(|d| *d.borrow_mut() = Some(Vec::new()));
}

/// LQ-R02b: stop collecting and return the logits in call order (empty when not collecting).
pub fn take_route_dump() -> Vec<f64> {
    ROUTE_DUMP.with(|d| d.borrow_mut().take().unwrap_or_default())
}

impl Moe {
    /// Experts and weights the router picks for `x`.
    pub fn route(&self, x: &[f64]) -> Vec<(usize, f64)> {
        let l = matvec(&self.router, x, self.experts);
        ROUTE_DUMP.with(|d| {
            if let Some(v) = d.borrow_mut().as_mut() {
                v.extend_from_slice(&l);
            }
        });
        let mx = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = l.iter().map(|v| (v - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        let mut idx: Vec<usize> = (0..self.experts).collect();
        idx.sort_by(|&a, &b| e[b].total_cmp(&e[a]).then(a.cmp(&b)));
        let mut top: Vec<(usize, f64)> = idx[..self.top_k].iter().map(|&i| (i, e[i] / z)).collect();
        // Diagnostic (stderr only, off by default): the router logits at the top-k cut, one line per call,
        // so that a near-tie between the k-th and the (k+1)-th expert can be told from a GPU defect.
        if astral_core::settings::var_os("ASTRAL_Q4_ROUTE_LOG").is_some() && self.top_k < self.experts {
            let (a, b) = (idx[self.top_k - 1], idx[self.top_k]);
            eprintln!("q4 route: k-th {a} {:.9e} next {b} {:.9e} gap {:.3e}", l[a], l[b], l[a] - l[b]);
        }
        if self.norm_topk_prob {
            let s: f64 = top.iter().map(|t| t.1).sum();
            top.iter_mut().for_each(|t| t.1 /= s);
        }
        top
    }

    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        let (h, i) = (x.len(), self.inter);
        let swiglu = |gu: &[f64], n: usize| -> Vec<f64> { (0..n).map(|j| silu(gu[j]) * gu[n + j]).collect() };
        let mut out = vec![0.0; h];
        for (e, w) in self.route(x) {
            let ew = self.weights.expert(e);
            let a = swiglu(&matvec(&ew.0, x, 2 * i), i);
            for (o, y) in out.iter_mut().zip(matvec(&ew.1, &a, h)) {
                *o += w * y;
            }
        }
        let si = self.shared_inter;
        let g = matvec(&self.shared_gate_proj, x, si);
        let u = matvec(&self.shared_up, x, si);
        let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        let sg = sigmoid(self.shared_gate.iter().zip(x).map(|(a, b)| a * b).sum());
        for (o, y) in out.iter_mut().zip(matvec(&self.shared_down, &a, h)) {
            *o += sg * y;
        }
        out
    }
}

#[derive(Debug, Clone)]
pub enum Mixer {
    Gdn(Gdn),
    Qsa(Qsa),
}

#[derive(Debug, Clone, PartialEq)]
pub enum MixerState {
    Gdn(GdnState),
    Qsa(QsaState),
}

#[derive(Debug, Clone)]
pub struct Layer {
    pub ple: Option<PleLayer>,
    pub attn_hc: GatedResidual,
    pub mixer: Mixer,
    pub mlp_hc: GatedResidual,
    pub moe: Moe,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub vocab: usize,
    pub hidden: usize,
    pub streams: usize,
    /// `embed_tokens.weight`, `[vocab][hidden]`.
    pub embed: Vec<f64>,
    pub layers: Vec<Layer>,
    /// `hyper_connection_mixer` (no inject weights).
    pub final_mix: GatedResidual,
    /// `lm_head.weight`, `[vocab][hidden]`.
    pub lm_head: Vec<f64>,
}

/// Per-layer session state, created on a layer's first call.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelState {
    pub ple: Vec<Option<PleState>>,
    pub mixers: Vec<Option<MixerState>>,
}

impl ModelState {
    pub fn new(layers: usize) -> Self {
        ModelState { ple: vec![None; layers], mixers: vec![None; layers] }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Forward {
    /// `[tokens][vocab]`.
    pub logits: Vec<f64>,
    /// Each layer's output streams, `[tokens][streams * hidden]`.
    pub layer_out: Vec<Vec<f64>>,
    /// Kept positions of every token in each QSA layer (`None` for GDN layers).
    pub kept: Vec<Option<Vec<Vec<usize>>>>,
}

/// Composition mistakes for the negative controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
enum Fault {
    None,
    NoPle,
    PleAfterMixer,
    InjectNormalised,
}

/// Width of a token's streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub streams: usize,
    pub hidden: usize,
}

/// The initial streams: each token's embedding row (`[tokens][hidden]`) repeated into every stream.
pub fn embed_streams(rows: &[f64], d: Dims) -> Vec<f64> {
    rows.chunks(d.hidden).flat_map(|r| r.repeat(d.streams)).collect()
}

/// The final mixer's output for every token, `[tokens][hidden]`.
pub fn final_hidden(mix: &GatedResidual, x: &[f64]) -> Vec<f64> {
    x.chunks(mix.streams * mix.hidden).flat_map(|t| mix.forward(t).input).collect()
}

fn hc_step(hc: &GatedResidual, d: Dims, x: &mut [f64], f: impl FnOnce(&[f64]) -> Vec<f64>, fault: Fault) {
    let c = d.streams * d.hidden;
    let mixed: Vec<_> = x.chunks(c).map(|t| hc.forward(t)).collect();
    let input: Vec<f64> = mixed.iter().flat_map(|m| m.input.iter().copied()).collect();
    let y = f(&input);
    for ((xt, m), yt) in x.chunks_mut(c).zip(&mixed).zip(y.chunks(d.hidden)) {
        if fault == Fault::InjectNormalised {
            let n = super::reference::rms_norm_groups(xt, &hc.norm, d.hidden, hc.eps);
            xt.copy_from_slice(&n);
        }
        inject(xt, yt, m.inject.as_ref().expect("a layer's gated residual has inject weights"));
    }
}

/// Each layer's output streams and, for QSA layers, every token's kept positions.
pub type LayerOutputs = (Vec<Vec<f64>>, Vec<Option<Vec<Vec<usize>>>>);

/// Runs layers `0..n` over the streams `x` (`[tokens][streams * hidden]`) in place, `layer(i)`
/// providing layer i (borrowed, or loaded one at a time). Returns each layer's output and QSA kept positions.
pub fn forward_layers<'a>(layer: impl FnMut(usize) -> Result<Cow<'a, Layer>>, n: usize, d: Dims, st: &mut ModelState, x: &mut [f64], tokens: &[i64]) -> Result<LayerOutputs> {
    forward_layers_with(layer, n, d, st, x, tokens, Fault::None)
}

fn forward_layers_with<'a>(layer: impl FnMut(usize) -> Result<Cow<'a, Layer>>, n: usize, d: Dims, st: &mut ModelState, x: &mut [f64], tokens: &[i64], fault: Fault) -> Result<LayerOutputs> {
    assert!(st.ple.len() == n && st.mixers.len() == n, "state for {} layers, model has {n}", st.mixers.len());
    let visits: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
    forward_visits_with(layer, &visits, d, st, x, tokens, fault)
}

/// Runs `visits` over the streams `x` in place, in order. A visit `(weight layer, state index)` runs
/// that layer (`layer(i)` provides weight layer i) with the PLE and mixer state at that index of `st`,
/// so two visits of one weight layer keep separate state. Returns each visit's output and QSA kept
/// positions.
pub fn forward_visits<'a>(layer: impl FnMut(usize) -> Result<Cow<'a, Layer>>, visits: &[(usize, usize)], d: Dims, st: &mut ModelState, x: &mut [f64], tokens: &[i64]) -> Result<LayerOutputs> {
    forward_visits_with(layer, visits, d, st, x, tokens, Fault::None)
}

fn forward_visits_with<'a>(
    mut layer: impl FnMut(usize) -> Result<Cow<'a, Layer>>,
    visits: &[(usize, usize)],
    d: Dims,
    st: &mut ModelState,
    x: &mut [f64],
    tokens: &[i64],
    fault: Fault,
) -> Result<LayerOutputs> {
    assert_eq!(x.len(), tokens.len() * d.streams * d.hidden);
    let (mut outs, mut kepts) = (Vec::with_capacity(visits.len()), Vec::with_capacity(visits.len()));
    for &(li, si) in visits {
        assert!(si < st.ple.len() && si < st.mixers.len(), "state index {si} of {}", st.mixers.len());
        let layer = layer(li)?;
        let layer: &Layer = &layer;
        let ple_add = |x: &mut [f64], st: &mut ModelState| {
            if let Some(p) = &layer.ple {
                let add = p.forward(st.ple[si].get_or_insert_with(|| p.new_state()), x, tokens);
                if fault != Fault::NoPle {
                    x.iter_mut().zip(add).for_each(|(a, b)| *a += b);
                }
            }
        };
        if fault != Fault::PleAfterMixer {
            ple_add(x, st);
        }
        let mut kept = None;
        let ms = st.mixers[si].get_or_insert_with(|| match &layer.mixer {
            Mixer::Gdn(g) => MixerState::Gdn(g.new_state()),
            Mixer::Qsa(_) => MixerState::Qsa(QsaState::default()),
        });
        hc_step(
            &layer.attn_hc,
            d,
            x,
            |inp| match (&layer.mixer, ms) {
                (Mixer::Gdn(g), MixerState::Gdn(s)) => g.forward(s, inp),
                (Mixer::Qsa(q), MixerState::Qsa(s)) => {
                    let (y, k) = q.forward_kept(s, inp);
                    kept = Some(k);
                    y
                }
                _ => panic!("layer {li}: mixer and state kinds differ"),
            },
            fault,
        );
        if fault == Fault::PleAfterMixer {
            ple_add(x, st);
        }
        hc_step(&layer.mlp_hc, d, x, |inp| inp.chunks(d.hidden).flat_map(|t| layer.moe.forward(t)).collect(), fault);
        outs.push(x.to_vec());
        kepts.push(kept);
    }
    Ok((outs, kepts))
}

impl Model {
    pub fn dims(&self) -> Dims {
        Dims { streams: self.streams, hidden: self.hidden }
    }

    pub fn new_state(&self) -> ModelState {
        ModelState::new(self.layers.len())
    }

    /// Logits for `tokens` following those already in `st`; calls may split a sequence anywhere.
    pub fn forward(&self, st: &mut ModelState, tokens: &[i64]) -> Forward {
        self.forward_with(st, tokens, Fault::None)
    }

    fn forward_with(&self, st: &mut ModelState, tokens: &[i64], fault: Fault) -> Forward {
        let h = self.hidden;
        let rows: Vec<f64> = tokens
            .iter()
            .flat_map(|&t| {
                let t = usize::try_from(t).expect("token id");
                assert!(t < self.vocab, "token {t} outside the vocabulary");
                self.embed[t * h..(t + 1) * h].iter().copied()
            })
            .collect();
        let mut x = embed_streams(&rows, self.dims());
        let (layer_out, kept) = forward_layers_with(|i| Ok(Cow::Borrowed(&self.layers[i])), self.layers.len(), self.dims(), st, &mut x, tokens, fault).expect("in-memory layers");
        let logits = final_hidden(&self.final_mix, &x).chunks(h).flat_map(|t| matvec(&self.lm_head, t, self.vocab)).collect();
        Forward { logits, layer_out, kept }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::config::GateKind;
    use super::super::ple_hash::PleHash;
    use super::super::reference::DenseTable;
    use super::*;
    use serde_json::Value;

    pub(crate) struct Fx {
        j: Value,
        data: Vec<f64>,
    }

    impl Fx {
        pub(crate) fn load() -> Self {
            let j: Value = serde_json::from_str(include_str!("testdata/model_oracle.json")).unwrap();
            let data: Vec<f64> = include_bytes!("testdata/model_oracle.bin").chunks_exact(4).map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap()))).collect();
            Fx { j, data }
        }

        fn t(&self, name: &str) -> Vec<f64> {
            let e = &self.j["tensors"][name];
            assert!(e.is_object(), "no tensor {name}");
            let (o, n) = (e["offset"].as_u64().unwrap() as usize, e["len"].as_u64().unwrap() as usize);
            self.data[o..o + n].to_vec()
        }

        fn c(&self, k: &str) -> usize {
            self.j["config"][k].as_u64().unwrap_or_else(|| panic!("config {k}")) as usize
        }

        fn ints(&self, name: &str) -> Vec<i64> {
            self.j["buffers"][name].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
        }

        fn hc(&self, p: &str, inject: bool) -> GatedResidual {
            GatedResidual {
                streams: self.c("hc_count"),
                hidden: self.c("hidden_size"),
                lowrank: self.c("hc_lowrank"),
                eps: self.j["config"]["rms_norm_eps"].as_f64().unwrap(),
                norm: self.t(&format!("{p}.hc_norm.weight")),
                down: self.t(&format!("{p}.input_mix_weight_down.weight")),
                up: self.t(&format!("{p}.input_mix_weight_up.weight")),
                inject: inject.then(|| self.t(&format!("{p}.block_inject_weight.weight"))),
            }
        }

        pub(crate) fn model(&self) -> Model {
            let cfg = &self.j["config"];
            let eps = cfg["rms_norm_eps"].as_f64().unwrap();
            let (h, s) = (self.c("hidden_size"), self.c("hc_count"));
            let rp = &cfg["rope_parameters"];
            let types: Vec<&str> = cfg["layer_types"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            let ple_ids: Vec<usize> = cfg["ple_layer_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            let layers = types
                .iter()
                .enumerate()
                .map(|(i, ty)| {
                    let p = format!("model.layers.{i}");
                    let mixer = match *ty {
                        "linear_attention" => Mixer::Gdn(Gdn {
                            hidden: h,
                            key_heads: self.c("linear_num_key_heads"),
                            value_heads: self.c("linear_num_value_heads"),
                            key_dim: self.c("linear_key_head_dim"),
                            value_dim: self.c("linear_value_head_dim"),
                            kernel: self.c("linear_conv_kernel_dim"),
                            eps,
                            gate: match cfg["output_gate_type"].as_str() {
                                Some("sigmoid") => GateKind::Sigmoid,
                                o => panic!("output gate {o:?}"),
                            },
                            in_qkv: self.t(&format!("{p}.linear_attn.in_proj_qkv.weight")),
                            in_z: self.t(&format!("{p}.linear_attn.in_proj_z.weight")),
                            in_b: self.t(&format!("{p}.linear_attn.in_proj_b.weight")),
                            in_a: self.t(&format!("{p}.linear_attn.in_proj_a.weight")),
                            conv: self.t(&format!("{p}.linear_attn.conv1d.weight")),
                            dt_bias: self.t(&format!("{p}.linear_attn.dt_bias")),
                            a_log: self.t(&format!("{p}.linear_attn.A_log")),
                            norm: self.t(&format!("{p}.linear_attn.norm.weight")),
                            out: self.t(&format!("{p}.linear_attn.out_proj.weight")),
                        }),
                        "indexed_attention" => {
                            let hd = self.c("head_dim");
                            Mixer::Qsa(Qsa {
                                hidden: h,
                                heads: self.c("num_attention_heads"),
                                kv_heads: self.c("num_key_value_heads"),
                                head_dim: hd,
                                rotary_dim: (hd as f64 * rp["partial_rotary_factor"].as_f64().unwrap()) as usize,
                                rope_theta: rp["rope_theta"].as_f64().unwrap(),
                                eps,
                                index_heads: self.c("indexer_n_heads"),
                                index_dim: self.c("indexer_head_dim"),
                                compress: self.c("indexer_compress_ratio"),
                                budget: self.c("indexer_budget"),
                                q_proj: self.t(&format!("{p}.self_attn.q_proj.weight")),
                                k_proj: self.t(&format!("{p}.self_attn.k_proj.weight")),
                                v_proj: self.t(&format!("{p}.self_attn.v_proj.weight")),
                                o_proj: self.t(&format!("{p}.self_attn.o_proj.weight")),
                                q_norm: self.t(&format!("{p}.self_attn.q_norm.weight")),
                                k_norm: self.t(&format!("{p}.self_attn.k_norm.weight")),
                                index_qk: self.t(&format!("{p}.self_attn.indexer.index_qk_proj.weight")),
                                index_q_norm: self.t(&format!("{p}.self_attn.indexer.q_layernorm.weight")),
                                index_k_norm: self.t(&format!("{p}.self_attn.indexer.k_layernorm.weight")),
                            })
                        }
                        other => panic!("layer type {other}"),
                    };
                    let ple = ple_ids.contains(&(i + 1)).then(|| {
                        let e = format!("{p}.ple.ple_embedding");
                        let hash = PleHash {
                            ngram: self.c("ngram_size"),
                            heads_per_ngram: self.c("heads_per_ngram"),
                            eos: cfg["eos_token_id"].as_i64().unwrap(),
                            multipliers: self.ints(&format!("{e}.layer_multipliers")),
                            head_sizes: self.ints(&format!("{e}.ngram_heads_vocab_sizes")),
                            head_offsets: self.ints(&format!("{e}.ngram_heads_offsets")),
                        };
                        let conv = self.t(&format!("{p}.ple.conv1d.weight"));
                        let head_dim = self.c("ple_embed_dim") / hash.heads();
                        PleLayer {
                            streams: s,
                            hidden: h,
                            eps,
                            head_dim,
                            hash,
                            table: Arc::new(DenseTable { head_dim, data: self.t(&format!("{e}.ngram_embedding.weight")) }),
                            key_proj: self.t(&format!("{p}.ple.key_proj.weight")),
                            value_proj: self.t(&format!("{p}.ple.value_proj.weight")),
                            norm_key: self.t(&format!("{p}.ple.norm_key.weight")),
                            norm_query: self.t(&format!("{p}.ple.norm_query.weight")),
                            norm_conv: self.t(&format!("{p}.ple.norm_conv.weight")),
                            kernel: self.c("ple_conv_kernel_size"),
                            dilation: self.c("ngram_size"),
                            conv,
                        }
                    });
                    Layer {
                        ple,
                        attn_hc: self.hc(&format!("{p}.attn_hyper_connection"), true),
                        mixer,
                        mlp_hc: self.hc(&format!("{p}.mlp_hyper_connection"), true),
                        moe: Moe {
                            experts: self.c("num_experts"),
                            top_k: self.c("num_experts_per_tok"),
                            inter: self.c("moe_intermediate_size"),
                            norm_topk_prob: cfg["norm_topk_prob"].as_bool().unwrap(),
                            router: self.t(&format!("{p}.mlp.gate.weight")),
                            weights: Arc::new(DenseExperts {
                                inter: self.c("moe_intermediate_size"),
                                hidden: h,
                                gate_up: self.t(&format!("{p}.mlp.experts.gate_up_proj")),
                                down: self.t(&format!("{p}.mlp.experts.down_proj")),
                            }),
                            shared_inter: self.c("shared_expert_intermediate_size"),
                            shared_gate_proj: self.t(&format!("{p}.mlp.shared_expert.gate_proj.weight")),
                            shared_up: self.t(&format!("{p}.mlp.shared_expert.up_proj.weight")),
                            shared_down: self.t(&format!("{p}.mlp.shared_expert.down_proj.weight")),
                            shared_gate: self.t(&format!("{p}.mlp.shared_expert_gate.weight")),
                        },
                    }
                })
                .collect();
            Model {
                vocab: self.c("vocab_size"),
                hidden: h,
                streams: s,
                embed: self.t("model.embed_tokens.weight"),
                layers,
                final_mix: self.hc("model.hyper_connection_mixer", false),
                lm_head: self.t("lm_head.weight"),
            }
        }

        pub(crate) fn tokens(&self) -> Vec<i64> {
            self.j["tokens"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
        }
    }

    /// Largest |a - b|; infinite when either side holds a NaN or an infinity (a bare
    /// `fold(0.0, f64::max)` skips NaN, so a NaN output would pass a `d < TOL` check).
    fn maxdiff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| if x.is_finite() && y.is_finite() { (x - y).abs() } else { f64::INFINITY }).fold(0.0, f64::max)
    }

    fn maxabs(a: &[f64]) -> f64 {
        assert!(a.iter().all(|v| v.is_finite()), "non-finite reference value");
        a.iter().fold(0.0, |m: f64, v| m.max(v.abs()))
    }

    /// float32 rounding through 6 layers, relative to each tensor's largest magnitude (observed 2.5e-7).
    const REL: f64 = 1e-5;

    #[test]
    fn matches_transformers() {
        let fx = Fx::load();
        assert_eq!(fx.j["modeling_sha256"], "58a0fbc68429fdf7e6e91062b885dbc44dd1b2970e46566a70abc39425d70c89");
        let tensors = fx.j["tensors"].as_object().unwrap();
        assert_eq!(tensors.values().map(|e| e["len"].as_u64().unwrap() as usize).sum::<usize>(), fx.data.len());
        let m = fx.model();
        assert_eq!(m.layers.iter().filter(|l| l.ple.is_some()).count(), 1);
        let fw = m.forward(&mut m.new_state(), &fx.tokens());
        for (i, out) in fw.layer_out.iter().enumerate() {
            let want = fx.t(&format!("layer_out.{i}"));
            let d = maxdiff(out, &want) / maxabs(&want).max(1.0);
            eprintln!("layer {i}: relative max diff {d:e} (largest |x| {:.2})", maxabs(&want));
            assert!(d < REL, "layer {i}: {d:e}");
        }
        for (i, k) in fw.kept.iter().enumerate() {
            let want = &fx.j["kept"][i.to_string()];
            match k {
                Some(k) => {
                    let w: Vec<Vec<usize>> = want.as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()).collect();
                    assert_eq!(k, &w, "layer {i} kept positions");
                }
                None => assert!(want.is_null(), "layer {i}"),
            }
        }
        let want = fx.t("logits");
        let d = maxdiff(&fw.logits, &want) / maxabs(&want).max(1.0);
        eprintln!("logits: relative max diff {d:e}");
        assert!(d < REL, "logits {d:e}");
    }

    #[test]
    fn chunked_equals_whole() {
        let fx = Fx::load();
        let m = fx.model();
        let toks = fx.tokens();
        let mut st = m.new_state();
        let whole = m.forward(&mut st, &toks).logits;
        for split in [1usize, 3, 4, 10] {
            let mut s2 = m.new_state();
            let got: Vec<f64> = toks.chunks(split).flat_map(|c| m.forward(&mut s2, c).logits).collect();
            assert_eq!(got, whole, "chunks of {split}");
            assert_eq!(s2, st, "state after chunks of {split}");
        }
    }

    #[test]
    fn negative_controls() {
        let fx = Fx::load();
        let m = fx.model();
        let toks = fx.tokens();
        let want = fx.t("logits");
        let far = |d: f64, what: &str| assert!(d > 100.0 * REL * maxabs(&want).max(1.0), "{what} not detected ({d:e})");
        for fault in [Fault::NoPle, Fault::PleAfterMixer, Fault::InjectNormalised] {
            far(maxdiff(&m.forward_with(&mut m.new_state(), &toks, fault).logits, &want), &format!("{fault:?}"));
        }
        let mut b = m.clone();
        b.layers.iter_mut().for_each(|l| l.moe.norm_topk_prob = false);
        far(maxdiff(&b.forward(&mut b.new_state(), &toks).logits, &want), "top-k weights not renormalised");
        let mut b = m.clone();
        b.layers.iter_mut().for_each(|l| l.moe.top_k = 1);
        far(maxdiff(&b.forward(&mut b.new_state(), &toks).logits, &want), "top-1 routing");
    }
}
