// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! CPU reference (f64) for the Qwen4 MTP block (Q4-13M), transcribed from transformers `MtpLayerHC` and
//! `MtpModel` (fbdb715c, `modeling_layers.py`; checkpoint names from `conversion_mapping.py`'s `MtpModel`
//! renames): `fc_embedding` is `e_proj`, `fc_hidden` `h_proj`, `pre_fc_norm_embedding` `enorm`,
//! `pre_fc_norm_hidden` `hnorm`, `mtp.layers.0` the block, `mtp.hyper_connection_mixer` the head mixer.
//!
//! A row takes the trunk's streams `h` of position i (after its last layer, before the final mixer) and the
//! embedding of token i + 1: `x_s = fc_hidden . hnorm(h)_s + fc_embedding . enorm(e)` for every stream s, then
//! the block (one QSA + MoE layer with its gated residuals, no PLE), then the head mixer, whose output goes
//! through the trunk's `lm_head` to predict token i + 2. The block's output streams are the `h` of the next,
//! self-fed step. Rows enter the block's QSA state in order, so row i sits at position i (transformers numbers
//! the shifted tokens from 1, but its indexer groups and its attention see only relative positions and cache
//! order, which are the same).
//!
//! `hnorm` is RMSNorm with `1 + w` over `streams * hidden` values. transformers normalises every stream on its
//! own (`group_size = hidden`, [`HNorm::PerStream`]); llama.cpp (#33778, `0a069810`), vLLM and SGLang take one
//! RMS over all streams ([`HNorm::Global`]). Both use the same weights.

use super::model_ref::{forward_visits, Dims, Layer, ModelState};
use super::reference::{matvec, rms_norm_groups, GatedResidual};
use astral_core::Result;
use std::borrow::Cow;

/// How `pre_fc_norm_hidden` takes the RMS of the trunk's streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HNorm {
    /// One RMS over all `streams * hidden` values (llama.cpp #33778, vLLM, SGLang).
    #[default]
    Global,
    /// One RMS per stream of `hidden` values (transformers `MtpLayerHC`).
    PerStream,
}

impl HNorm {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "global" => Some(HNorm::Global),
            "stream" => Some(HNorm::PerStream),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            HNorm::Global => "global",
            HNorm::PerStream => "stream",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Mtp {
    pub dims: Dims,
    pub eps: f64,
    /// `pre_fc_norm_embedding.weight`, `[hidden]`.
    pub enorm: Vec<f64>,
    /// `pre_fc_norm_hidden.weight`, `[streams * hidden]`.
    pub hnorm: Vec<f64>,
    /// `fc_embedding.weight`, `[hidden][hidden]`.
    pub fc_e: Vec<f64>,
    /// `fc_hidden.weight`, `[hidden][hidden]`.
    pub fc_h: Vec<f64>,
    /// `mtp.layers.0`: a QSA layer without PLE.
    pub layer: Layer,
    /// `mtp.hyper_connection_mixer` (no inject weights).
    pub head: GatedResidual,
}

/// What [`Mtp::forward`] returns for its rows.
#[derive(Debug, Clone, Default)]
pub struct MtpRows {
    /// The block's output streams, `[rows][streams * hidden]`: the next self-fed step's `h`.
    pub out: Vec<f64>,
    /// The head mixer's output, `[rows][hidden]`: `lm_head` turns it into the draft logits.
    pub hidden: Vec<f64>,
}

impl Mtp {
    /// The block's state (one QSA state), empty.
    pub fn new_state(&self) -> ModelState {
        ModelState::new(1)
    }

    /// The block's input streams: `h` `[rows][streams * hidden]`, `e` the raw embedding rows `[rows][hidden]`.
    pub fn inputs(&self, h: &[f64], e: &[f64], norm: HNorm) -> Vec<f64> {
        let (s, hd) = (self.dims.streams, self.dims.hidden);
        assert!(h.len().is_multiple_of(s * hd) && e.len() * s == h.len(), "MTP inputs: {} h values, {} embedding values", h.len(), e.len());
        let mut x = Vec::with_capacity(h.len());
        for (hr, er) in h.chunks(s * hd).zip(e.chunks(hd)) {
            let ep = matvec(&self.fc_e, &rms_norm_groups(er, &self.enorm, hd, self.eps), hd);
            let group = match norm {
                HNorm::Global => s * hd,
                HNorm::PerStream => hd,
            };
            let hn = rms_norm_groups(hr, &self.hnorm, group, self.eps);
            for st in hn.chunks(hd) {
                x.extend(matvec(&self.fc_h, st, hd).iter().zip(&ep).map(|(a, b)| a + b));
            }
        }
        x
    }

    /// Runs the rows (`h` and `e` as in [`Mtp::inputs`]) through the block at the state's next positions.
    pub fn forward(&self, st: &mut ModelState, h: &[f64], e: &[f64], norm: HNorm) -> Result<MtpRows> {
        let mut x = self.inputs(h, e, norm);
        let rows = e.len() / self.dims.hidden;
        forward_visits(|_| Ok(Cow::Borrowed(&self.layer)), &[(0, 0)], self.dims, st, &mut x, &vec![0i64; rows])?;
        let hidden = x.chunks(self.dims.streams * self.dims.hidden).flat_map(|t| self.head.forward(t).input).collect();
        Ok(MtpRows { out: x, hidden })
    }
}

#[cfg(test)]
mod tests {
    use super::super::model_ref::{DenseExperts, Mixer, Moe};
    use super::super::qsa_ref::Qsa;
    use super::super::reference::GatedResidual;
    use super::*;
    use std::sync::Arc;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
        fn v(&mut self, n: usize, s: f64) -> Vec<f64> {
            (0..n).map(|_| self.f() * s).collect()
        }
    }

    fn tiny() -> Mtp {
        let (st, h, r) = (4usize, 16usize, 6usize);
        let mut g = Rng(3);
        let hc = |g: &mut Rng, inject: bool| GatedResidual {
            streams: st,
            hidden: h,
            lowrank: r,
            eps: 1e-6,
            norm: g.v(st * h, 0.2),
            down: g.v(r * st * h, 0.25),
            up: g.v(st * h * r, 0.4),
            inject: inject.then(|| g.v(st * st * h, 0.25)),
        };
        let (heads, kvh, hd, ih, idim) = (4usize, 2usize, 8usize, 4usize, 8usize);
        let q = Qsa {
            hidden: h,
            heads,
            kv_heads: kvh,
            head_dim: hd,
            rotary_dim: 4,
            rope_theta: 10000.0,
            eps: 1e-6,
            index_heads: ih,
            index_dim: idim,
            compress: 4,
            budget: 8,
            q_proj: g.v(2 * heads * hd * h, 0.25),
            k_proj: g.v(kvh * hd * h, 0.25),
            v_proj: g.v(kvh * hd * h, 0.25),
            o_proj: g.v(h * heads * hd, 0.2),
            q_norm: g.v(hd, 0.2),
            k_norm: g.v(hd, 0.2),
            index_qk: g.v((ih + 1) * idim * h, 0.25),
            index_q_norm: g.v(idim, 0.2),
            index_k_norm: g.v(idim, 0.2),
        };
        let (ex, inter, si) = (8usize, 8usize, 12usize);
        let moe = Moe {
            experts: ex,
            top_k: 2,
            inter,
            norm_topk_prob: true,
            router: g.v(ex * h, 0.25),
            weights: Arc::new(DenseExperts { inter, hidden: h, gate_up: g.v(ex * 2 * inter * h, 0.25), down: g.v(ex * h * inter, 0.35) }),
            shared_inter: si,
            shared_gate_proj: g.v(si * h, 0.25),
            shared_up: g.v(si * h, 0.25),
            shared_down: g.v(h * si, 0.3),
            shared_gate: g.v(h, 0.25),
        };
        let layer = Layer { ple: None, attn_hc: hc(&mut g, true), mixer: Mixer::Qsa(q), mlp_hc: hc(&mut g, true), moe };
        Mtp { dims: Dims { streams: st, hidden: h }, eps: 1e-6, enorm: g.v(h, 0.2), hnorm: g.v(st * h, 0.2), fc_e: g.v(h * h, 0.25), fc_h: g.v(h * h, 0.25), layer, head: hc(&mut g, false) }
    }

    #[test]
    fn inputs_follow_the_formula() {
        let m = tiny();
        let (s, h) = (m.dims.streams, m.dims.hidden);
        let mut g = Rng(9);
        // Streams with very different scales, as in the release (RMS about 1.1, 3.4, 3.0, 1.5).
        let hr: Vec<f64> = (0..s * h).map(|i| g.f() * [1.1, 3.4, 3.0, 1.5][i / h]).collect();
        let er = g.v(h, 1.0);
        let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64 + 1e-6).sqrt();
        let en: Vec<f64> = er.iter().zip(&m.enorm).map(|(x, w)| x / rms(&er) * (1.0 + w)).collect();
        let ep: Vec<f64> = (0..h).map(|i| (0..h).map(|j| m.fc_e[i * h + j] * en[j]).sum()).collect();
        for (norm, per) in [(HNorm::Global, false), (HNorm::PerStream, true)] {
            let x = m.inputs(&hr, &er, norm);
            for k in 0..s {
                let src = &hr[k * h..(k + 1) * h];
                let r = if per { rms(src) } else { rms(&hr) };
                let hn: Vec<f64> = src.iter().zip(&m.hnorm[k * h..]).map(|(x, w)| x / r * (1.0 + w)).collect();
                for i in 0..h {
                    let want = (0..h).map(|j| m.fc_h[i * h + j] * hn[j]).sum::<f64>() + ep[i];
                    assert!((x[k * h + i] - want).abs() < 1e-12, "{norm:?} stream {k} column {i}");
                }
            }
        }
        // The two norms differ when the streams' RMS differ, and agree when they are equal.
        assert_ne!(m.inputs(&hr, &er, HNorm::Global), m.inputs(&hr, &er, HNorm::PerStream));
        let same: Vec<f64> = hr[..h].repeat(s);
        let (a, b) = (m.inputs(&same, &er, HNorm::Global), m.inputs(&same, &er, HNorm::PerStream));
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-12));
    }

    #[test]
    fn rows_split_anywhere_give_the_same_output() {
        let m = tiny();
        let (s, h) = (m.dims.streams, m.dims.hidden);
        let mut g = Rng(21);
        let n = 23;
        let hs = g.v(n * s * h, 2.0);
        let es = g.v(n * h, 1.0);
        for norm in [HNorm::Global, HNorm::PerStream] {
            let whole = m.forward(&mut m.new_state(), &hs, &es, norm).unwrap();
            assert!(whole.out.iter().chain(&whole.hidden).all(|v| v.is_finite()));
            for split in [1usize, 5, 9] {
                let mut st = m.new_state();
                let (mut out, mut hid) = (Vec::new(), Vec::new());
                let mut a = 0;
                while a < n {
                    let b = (a + split).min(n);
                    let r = m.forward(&mut st, &hs[a * s * h..b * s * h], &es[a * h..b * h], norm).unwrap();
                    out.extend(r.out);
                    hid.extend(r.hidden);
                    a = b;
                }
                let d = out.iter().zip(&whole.out).chain(hid.iter().zip(&whole.hidden)).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                assert!(d < 1e-9, "{norm:?} split {split}: {d:e}");
            }
        }
    }

    #[test]
    fn hnorm_names() {
        assert_eq!(HNorm::parse("global"), Some(HNorm::Global));
        assert_eq!(HNorm::parse("stream"), Some(HNorm::PerStream));
        assert_eq!(HNorm::parse("x"), None);
        assert_eq!(HNorm::default().name(), "global");
    }
}
