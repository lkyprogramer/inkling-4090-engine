// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! LQ-R00: the CPU reference (f64) of the Looped-Qwen4 recurrence on top of the trunk reference,
//! transcribed from loopedqwen-next `8288d80a` (`loop_math.py`, `model.py`) for the configuration
//! of the released `ckpt_best`: mixer source `core_exit`, `delta_rms_match`, LoopCD off.
//!
//! Pass 0 is the stock trunk; the streams after the prelude are the anchor `a`. Each further pass
//! p = 1..T-1 starts from the workspace entry
//! `x = a + tanh(g_s) (ŝ - a) + tanh(g_m) rms_match(B A [n_s(s), n_a(a)], a)`, where `s` is the
//! previous pass's core exit and `ŝ = rms_match(n_s(s), a)` (`s_hat_mode = rms_match`) or
//! `n_s(s) rms(a)` (`mul_ref_rms`). Before each mixer layer of the core it applies the cross-pass
//! mixer `x = x + tanh(δκ) x + tanh(γ) rms_match(B A n(s), x)`, again with the previous exit `s`.
//! Norms are per-stream RMSNorms with `(1 + w)`; `rms_match(u, r)` rescales each stream of `u` to
//! the RMS of the same stream of `r` (eps 1e-6 inside both roots). A gate is
//! `base + pass[p_eff] + rem[r_eff]`, the slots clamped to the trained range. The coda runs on the
//! last exit. Every visit has state of its own (see [`ExecutionPlan::looped`]). The checkpoint
//! stores f32; the reference widens and folds in f64.
//!
//! The checkpoint's LoRA adapters (core layers, per pass; coda layers) are refused unless every
//! `lora_b` is exactly zero, which makes them the identity; a non-zero adapter would have to be
//! folded into the layer weights first.

use super::model_ref::{forward_visits, Dims, Layer, LayerOutputs, ModelState};
use super::plan::ExecutionPlan;
use super::reference::rms_norm_groups;
use astral_core::{AstralError, Result};
use astral_loader::safetensors::Safetensors;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ops::Range;
use std::path::Path;

/// `RMS_EPS` of `loop_math.py`: the norms and `rms_match`.
pub const EPS: f64 = 1e-6;

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("qwen4-loop: {m}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SHatMode {
    RmsMatch,
    MulRefRms,
}

impl SHatMode {
    pub fn name(self) -> &'static str {
        match self {
            SHatMode::RmsMatch => "rms_match",
            SHatMode::MulRefRms => "mul_ref_rms",
        }
    }

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "rms_match" => Ok(SHatMode::RmsMatch),
            "mul_ref_rms" => Ok(SHatMode::MulRefRms),
            o => Err(format!("s_hat_mode {o:?} is not rms_match or mul_ref_rms")),
        }
    }
}

/// The ablations of `forward_from_anchor` this reference runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ablation {
    None,
    /// The entry returns the anchor and the mixers pass through (`anchor_only` with `delta_rms_match`).
    AnchorOnly,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoopConfig {
    pub core: Range<u32>,
    pub num_passes: u32,
    pub max_passes: u32,
    pub max_trained_passes: u32,
    pub streams: usize,
    pub hidden: usize,
    pub entry_rank: usize,
    pub mixer_rank: usize,
    pub mixer_layers: Vec<u32>,
    pub s_hat: SHatMode,
}

impl LoopConfig {
    /// The `loop_config` of `ckpt_best.json` (or the object itself). Options this reference does not
    /// implement are refused.
    pub fn from_value(v: &Value) -> std::result::Result<Self, String> {
        let c = v.get("loop_config").unwrap_or(v);
        let u = |k: &str| c.get(k).and_then(Value::as_u64).ok_or_else(|| format!("loop_config.{k}: missing or not an unsigned integer"));
        let s = |k: &str| c.get(k).and_then(Value::as_str).ok_or_else(|| format!("loop_config.{k}: missing or not a string"));
        let b = |k: &str| c.get(k).and_then(Value::as_bool).ok_or_else(|| format!("loop_config.{k}: missing or not a bool"));
        if s("mixer_source")? != "core_exit" {
            return Err(format!("mixer_source {:?}: only core_exit is implemented", s("mixer_source")?));
        }
        if !b("delta_rms_match")? {
            return Err("delta_rms_match = false is not implemented".into());
        }
        if !b("per_pass_conditioning")? {
            return Err("per_pass_conditioning = false is not implemented".into());
        }
        let omega = c.get("loop_cd_omega").and_then(Value::as_f64).ok_or("loop_config.loop_cd_omega: missing or not a number")?;
        if omega != 0.0 {
            return Err(format!("loop_cd_omega {omega}: LoopCD is not implemented"));
        }
        let to32 = |k: &str| u(k).and_then(|x| u32::try_from(x).map_err(|_| format!("loop_config.{k}: {x} is too large")));
        let core = to32("core_start")?..to32("core_end")?;
        if core.start == 0 || core.start >= core.end {
            return Err(format!("core {}..{}: need 0 < core_start < core_end", core.start, core.end));
        }
        let mixer_layers = c
            .get("mixer_layers")
            .and_then(Value::as_array)
            .ok_or("loop_config.mixer_layers: missing or not a list")?
            .iter()
            .map(|x| x.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| format!("mixer layer {x}")))
            .collect::<std::result::Result<Vec<u32>, String>>()?;
        if mixer_layers.iter().any(|l| !core.contains(l)) || mixer_layers.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!("mixer layers {mixer_layers:?}: must be strictly increasing inside the core {}..{}", core.start, core.end));
        }
        let (max_passes, max_trained_passes, num_passes) = (to32("max_passes")?, to32("max_trained_passes")?, to32("num_passes")?);
        if max_passes < 2 || num_passes == 0 || num_passes > max_passes {
            return Err(format!("passes: num {num_passes}, max {max_passes}"));
        }
        Ok(LoopConfig {
            core,
            num_passes,
            max_passes,
            max_trained_passes,
            streams: u("hc_count")? as usize,
            hidden: u("hidden_size")? as usize,
            entry_rank: u("entry_rank")? as usize,
            mixer_rank: u("mixer_rank")? as usize,
            mixer_layers,
            s_hat: SHatMode::parse(s("s_hat_mode")?)?,
        })
    }

    /// Rows of each pass / rem gate table (`max_extra_passes`).
    pub fn slots(&self) -> usize {
        (self.max_passes - 1) as usize
    }

    /// `(p_eff, r_eff)` of extra pass `p` of `total` (`LoopNextConfig.pass_indices`): `(p - 1, total - 1 - p)`
    /// clamped to `min(max_passes - 2, max(0, max_trained_passes - 2))`.
    pub fn pass_indices(&self, p: u32, total: u32) -> (usize, usize) {
        assert!(p >= 1 && p < total, "extra pass {p} of {total}");
        let cap = (self.max_passes - 2).min(self.max_trained_passes.saturating_sub(2));
        ((p - 1).min(cap) as usize, (total - 1 - p).min(cap) as usize)
    }
}

/// A per-element gate: `base` (`[streams * hidden]`) plus one row of each `[slots][streams * hidden]` table.
#[derive(Debug, Clone)]
pub struct Gates {
    pub base: Vec<f64>,
    pub pass: Vec<f64>,
    pub rem: Vec<f64>,
}

impl Gates {
    /// `(base + pass[p]) + rem[r]`, in the order `effective_gates` adds.
    pub fn fold(&self, p: usize, r: usize) -> Vec<f64> {
        let n = self.base.len();
        self.base.iter().zip(&self.pass[p * n..(p + 1) * n]).zip(&self.rem[r * n..(r + 1) * n]).map(|((b, q), s)| b + q + s).collect()
    }
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + EPS).sqrt()
}

/// Each stream (`hidden` values) of `u` scaled to the RMS of the same stream of `r`.
pub fn rms_match(u: &[f64], r: &[f64], hidden: usize) -> Vec<f64> {
    assert_eq!(u.len(), r.len());
    u.chunks(hidden)
        .zip(r.chunks(hidden))
        .flat_map(|(us, rs)| {
            let k = rms(rs) / rms(us);
            us.iter().map(move |v| v * k)
        })
        .collect()
}

/// `w` row-major `[rows][x.len()]`.
fn matvec(w: &[f64], x: &[f64]) -> Vec<f64> {
    assert!(w.len().is_multiple_of(x.len()));
    w.chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// `FourStreamWorkspaceEntry`: `a` is `entry_a` (`[rank][2 * streams * hidden]`), `b` is `entry_b`
/// (`[streams * hidden][rank]`).
#[derive(Debug, Clone)]
pub struct Entry {
    pub norm_s: Vec<f64>,
    pub norm_a: Vec<f64>,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub g_state: Gates,
    pub g_mix: Gates,
}

impl Entry {
    /// One token: the anchor streams `a` and the previous exit `s` (`streams * hidden` each).
    pub fn forward(&self, a: &[f64], s: &[f64], hidden: usize, (p, r): (usize, usize), mode: SHatMode) -> Vec<f64> {
        let na = rms_norm_groups(a, &self.norm_a, hidden, EPS);
        let ns = rms_norm_groups(s, &self.norm_s, hidden, EPS);
        let s_hat = match mode {
            SHatMode::RmsMatch => rms_match(&ns, a, hidden),
            SHatMode::MulRefRms => ns
                .chunks(hidden)
                .zip(a.chunks(hidden))
                .flat_map(|(n, r)| {
                    let k = rms(r);
                    n.iter().map(move |v| v * k)
                })
                .collect(),
        };
        let cat: Vec<f64> = ns.iter().chain(&na).copied().collect();
        let delta = rms_match(&matvec(&self.b, &matvec(&self.a, &cat)), a, hidden);
        let (gs, gm) = (self.g_state.fold(p, r), self.g_mix.fold(p, r));
        (0..a.len()).map(|i| a[i] + gs[i].tanh() * (s_hat[i] - a[i]) + gm[i].tanh() * delta[i]).collect()
    }
}

/// `GroupedCrossPassMixer` before core layer `layer`: `a` is `mix_a` (`[rank][streams * hidden]`),
/// `b` is `mix_b` (`[streams * hidden][rank]`).
#[derive(Debug, Clone)]
pub struct CrossMixer {
    pub layer: u32,
    pub norm: Vec<f64>,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub gamma: Gates,
    pub dkappa: Gates,
}

impl CrossMixer {
    /// One token: the streams `x` entering the layer and the previous exit `m`.
    pub fn forward(&self, x: &[f64], m: &[f64], hidden: usize, (p, r): (usize, usize)) -> Vec<f64> {
        let u = rms_norm_groups(m, &self.norm, hidden, EPS);
        let delta = rms_match(&matvec(&self.b, &matvec(&self.a, &u)), x, hidden);
        let (g, dk) = (self.gamma.fold(p, r), self.dkappa.fold(p, r));
        (0..x.len()).map(|i| x[i] + dk[i].tanh() * x[i] + g[i].tanh() * delta[i]).collect()
    }
}

/// tanh of the gates of extra passes 1..T-1 of a fixed T, folded at their clamped (p, r) slots
/// ([`LoopConfig::pass_indices`]) in f64 and rounded to f32 once: what the device loop (LQ-R01) adds.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldedTanh {
    pub passes: u32,
    /// Per extra pass (index p - 1): the entry's state and mix gates.
    pub state: Vec<Vec<f32>>,
    pub mix: Vec<Vec<f32>>,
    /// Per mixer, per extra pass: tanh(gamma), tanh(delta_kappa).
    pub gamma: Vec<Vec<Vec<f32>>>,
    pub dkappa: Vec<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone)]
pub struct LoopRef {
    pub cfg: LoopConfig,
    pub entry: Entry,
    pub mixers: Vec<CrossMixer>,
    /// LoRA `lora_b` tensors checked to be all zero by [`LoopRef::open`].
    pub zero_lora_b: usize,
}

fn f32_tensor(st: &Safetensors, used: &mut BTreeSet<String>, name: &str, shape: &[usize]) -> Result<Vec<f64>> {
    let t = st.tensor(name).ok_or_else(|| bad(format!("no tensor {name}")))?;
    if t.dtype != "F32" || t.shape.iter().map(|&x| x as usize).ne(shape.iter().copied()) {
        return Err(bad(format!("{name}: {} {:?}, expected F32 {shape:?}", t.dtype, t.shape)));
    }
    used.insert(name.to_string());
    Ok(st.read_f32(t)?.into_iter().map(f64::from).collect())
}

fn gates(st: &Safetensors, used: &mut BTreeSet<String>, prefix: &str, names: [&str; 3], c: &LoopConfig) -> Result<Gates> {
    let (s, h, k) = (c.streams, c.hidden, c.slots());
    Ok(Gates {
        base: f32_tensor(st, used, &format!("{prefix}{}", names[0]), &[s, h])?,
        pass: f32_tensor(st, used, &format!("{prefix}{}", names[1]), &[k, s, h])?,
        rem: f32_tensor(st, used, &format!("{prefix}{}", names[2]), &[k, s, h])?,
    })
}

impl LoopRef {
    /// Reads `ckpt_best.json` and `ckpt_best.safetensors` from `dir`. Every tensor is either one this
    /// reference reads (F32, the shape the configuration implies) or a LoRA tensor, and every
    /// `lora_b` must be all zero.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let v: Value = serde_json::from_slice(&std::fs::read(dir.join("ckpt_best.json"))?).map_err(|e| bad(format!("ckpt_best.json: {e}")))?;
        let cfg = LoopConfig::from_value(&v).map_err(bad)?;
        let st = Safetensors::open(dir.join("ckpt_best.safetensors"))?;
        let (s, h, sd) = (cfg.streams, cfg.hidden, cfg.streams * cfg.hidden);
        let mut used = BTreeSet::new();
        let entry = Entry {
            norm_s: f32_tensor(&st, &mut used, "workspace_entry.norm_s.weight", &[s, h])?,
            norm_a: f32_tensor(&st, &mut used, "workspace_entry.norm_a.weight", &[s, h])?,
            a: f32_tensor(&st, &mut used, "workspace_entry.entry_a", &[cfg.entry_rank, 2 * sd])?,
            b: f32_tensor(&st, &mut used, "workspace_entry.entry_b", &[sd, cfg.entry_rank])?,
            g_state: gates(&st, &mut used, "workspace_entry.", ["g_state_base", "g_state_pass", "g_state_rem"], &cfg)?,
            g_mix: gates(&st, &mut used, "workspace_entry.", ["g_mix_base", "g_mix_pass", "g_mix_rem"], &cfg)?,
        };
        let mut mixers = Vec::with_capacity(cfg.mixer_layers.len());
        for &l in &cfg.mixer_layers {
            let p = format!("cross_pass_mixers.{l}.");
            mixers.push(CrossMixer {
                layer: l,
                norm: f32_tensor(&st, &mut used, &format!("{p}norm.weight"), &[s, h])?,
                a: f32_tensor(&st, &mut used, &format!("{p}mix_a"), &[cfg.mixer_rank, sd])?,
                b: f32_tensor(&st, &mut used, &format!("{p}mix_b"), &[sd, cfg.mixer_rank])?,
                gamma: gates(&st, &mut used, &p, ["gamma", "gamma_pass", "gamma_rem"], &cfg)?,
                dkappa: gates(&st, &mut used, &p, ["delta_kappa", "dkappa_pass", "dkappa_rem"], &cfg)?,
            });
        }
        let mut zero_lora_b = 0;
        for name in st.names() {
            if used.contains(name) {
                continue;
            }
            if !["lora_a", "lora_b", "pass_delta", "rem_delta"].iter().any(|k| name.rsplit('.').next() == Some(*k)) {
                return Err(bad(format!("{name}: not a tensor this reference reads, nor a LoRA tensor")));
            }
            if name.ends_with(".lora_b") {
                let t = st.tensor(name).expect("listed tensor");
                if t.dtype != "F32" || st.read_f32(t)?.iter().any(|&x| x != 0.0) {
                    return Err(bad(format!("{name}: a non-zero (or non-F32) LoRA B is not implemented; fold it into the layer weights first")));
                }
                zero_lora_b += 1;
            }
        }
        Ok(LoopRef { cfg, entry, mixers, zero_lora_b })
    }

    /// The gates of a fixed `passes` (at least 1; T = 1 has no extra pass), folded and through tanh.
    pub fn folded_tanh(&self, passes: u32) -> FoldedTanh {
        assert!(passes >= 1 && passes <= self.cfg.max_passes, "passes {passes}");
        let t = |g: &Gates, slot: (usize, usize)| g.fold(slot.0, slot.1).iter().map(|v| v.tanh() as f32).collect::<Vec<f32>>();
        let slots: Vec<(usize, usize)> = (1..passes).map(|p| self.cfg.pass_indices(p, passes)).collect();
        FoldedTanh {
            passes,
            state: slots.iter().map(|&s| t(&self.entry.g_state, s)).collect(),
            mix: slots.iter().map(|&s| t(&self.entry.g_mix, s)).collect(),
            gamma: self.mixers.iter().map(|m| slots.iter().map(|&s| t(&m.gamma, s)).collect()).collect(),
            dkappa: self.mixers.iter().map(|m| slots.iter().map(|&s| t(&m.dkappa, s)).collect()).collect(),
        }
    }

    /// LQ-R02 negative controls, two wrong folds of [`Self::folded_tanh`]: `rem_flip` takes the other
    /// remaining-passes row (`r ^ 1`, both trained); otherwise each gate is its `base` alone, without
    /// the pass and rem rows.
    pub fn folded_tanh_wrong(&self, passes: u32, rem_flip: bool) -> FoldedTanh {
        assert!(passes >= 1 && passes <= self.cfg.max_passes, "passes {passes}");
        assert!(self.cfg.max_passes >= 3, "a rem flip needs two rem rows");
        let t = |g: &Gates, (p, r): (usize, usize)| {
            let x = if rem_flip { g.fold(p, r ^ 1) } else { g.base.clone() };
            x.iter().map(|v| v.tanh() as f32).collect::<Vec<f32>>()
        };
        let slots: Vec<(usize, usize)> = (1..passes).map(|p| self.cfg.pass_indices(p, passes)).collect();
        FoldedTanh {
            passes,
            state: slots.iter().map(|&s| t(&self.entry.g_state, s)).collect(),
            mix: slots.iter().map(|&s| t(&self.entry.g_mix, s)).collect(),
            gamma: self.mixers.iter().map(|m| slots.iter().map(|&s| t(&m.gamma, s)).collect()).collect(),
            dkappa: self.mixers.iter().map(|m| slots.iter().map(|&s| t(&m.dkappa, s)).collect()).collect(),
        }
    }

    /// Runs `plan` over the streams `x` (`[tokens][streams * hidden]`) in place, `layer(i)` providing
    /// weight layer i and `st` holding one state per visit (the visit id is the state index). `plan` must
    /// be [`ExecutionPlan::looped`] over this checkpoint's core. Returns each visit's output and QSA kept
    /// positions. Calls may split a sequence anywhere: the entry and the mixers act per token.
    #[allow(clippy::too_many_arguments)]
    pub fn run<'a>(
        &self,
        plan: &ExecutionPlan,
        mut layer: impl FnMut(usize) -> Result<Cow<'a, Layer>>,
        d: Dims,
        st: &mut ModelState,
        x: &mut [f64],
        tokens: &[i64],
        ablation: Ablation,
    ) -> Result<LayerOutputs> {
        let c = &self.cfg;
        if (d.streams, d.hidden) != (c.streams, c.hidden) {
            return Err(bad(format!("streams {} x {} for a loop of {} x {}", d.streams, d.hidden, c.streams, c.hidden)));
        }
        let n = plan.visits.iter().map(|v| v.weight_layer + 1).max().unwrap_or(0);
        let passes = plan.visits.iter().filter(|v| v.weight_layer == c.core.start).count() as u32;
        let want: Vec<u32> = (0..c.core.end).chain((1..passes).flat_map(|_| c.core.clone())).chain(c.core.end..n).collect();
        if passes == 0 || plan.visits.iter().map(|v| v.weight_layer).ne(want.iter().copied()) {
            return Err(bad(format!("the plan is not a looped plan over the core {}..{}", c.core.start, c.core.end)));
        }
        if st.mixers.len() != plan.visits.len() || st.ple.len() != plan.visits.len() {
            return Err(bad(format!("state for {} visits, the plan has {}", st.mixers.len(), plan.visits.len())));
        }
        let w = d.streams * d.hidden;
        let (mut anchor, mut exit): (Option<Vec<f64>>, Option<Vec<f64>>) = (None, None);
        let (mut outs, mut kepts) = (Vec::with_capacity(plan.visits.len()), Vec::with_capacity(plan.visits.len()));
        for (i, v) in plan.visits.iter().enumerate() {
            let (l, p) = (v.weight_layer, plan.pass_of(i));
            if p > 0 && ablation == Ablation::None {
                let slot = c.pass_indices(p, passes);
                let s = exit.as_deref().expect("a further pass follows a core exit");
                if l == c.core.start {
                    let a = anchor.as_deref().expect("the prelude ran");
                    let y: Vec<f64> = a.chunks(w).zip(s.chunks(w)).flat_map(|(at, stok)| self.entry.forward(at, stok, d.hidden, slot, c.s_hat)).collect();
                    x.copy_from_slice(&y);
                }
                if let Some(m) = self.mixers.iter().find(|m| m.layer == l) {
                    let y: Vec<f64> = x.chunks(w).zip(s.chunks(w)).flat_map(|(xt, stok)| m.forward(xt, stok, d.hidden, slot)).collect();
                    x.copy_from_slice(&y);
                }
            } else if p > 0 && l == c.core.start {
                x.copy_from_slice(anchor.as_deref().expect("the prelude ran"));
            }
            let (mut o, mut k) = forward_visits(&mut layer, &[(l as usize, i)], d, st, x, tokens)?;
            outs.push(o.pop().expect("one visit"));
            kepts.push(k.pop().expect("one visit"));
            if p == 0 && l + 1 == c.core.start {
                anchor = Some(x.to_vec());
            }
            if l + 1 == c.core.end {
                exit = Some(x.to_vec());
            }
        }
        Ok((outs, kepts))
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::LayerKind;
    use super::super::model_ref::tests::Fx;
    use super::super::model_ref::{embed_streams, forward_layers, Mixer, Model};
    use super::*;
    use serde_json::json;

    const CORE: Range<u32> = 2..5;

    fn rnd(seed: &mut u64, n: usize, scale: f64) -> Vec<f64> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((*seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// The released checkpoint's loop_config.
    fn release_cfg() -> Value {
        json!({"core_start": 12, "core_end": 28, "num_passes": 3, "max_passes": 8, "max_trained_passes": 3, "hc_count": 4, "hidden_size": 2048,
               "entry_rank": 128, "mixer_rank": 128, "mixer_layers": [15, 19, 23, 27], "lora_rank": 16, "lora_alpha": 32.0, "coda_lora_rank": 16,
               "coda_lora_layers": 8, "gate_lora_rank": 16, "coda_gate_lora_rank": 0, "per_pass_conditioning": true, "fp32_lora_eval": false,
               "grad_checkpoint": true, "s_hat_mode": "rms_match", "mixer_source": "core_exit", "loop_cd_omega": 0.0, "loop_cd_ref": "first",
               "loop_cd_rms_match": true, "loop_cd_rms_mode": "per_stream", "delta_rms_match": true, "anchor_dropout": 0.2})
    }

    fn gates(seed: &mut u64, sd: usize, slots: usize, scale: f64) -> Gates {
        Gates { base: rnd(seed, sd, scale), pass: rnd(seed, slots * sd, scale), rem: rnd(seed, slots * sd, scale) }
    }

    /// A loop over the fixture model's core 2..5 (GDN, QSA, GDN), mixers before layers 3 and 4.
    fn fixture_loop(m: &Model) -> LoopRef {
        let (s, h) = (m.streams, m.hidden);
        let sd = s * h;
        let mut seed = 20_261_206;
        let mut cfg = LoopConfig::from_value(&release_cfg()).unwrap();
        (cfg.core, cfg.streams, cfg.hidden, cfg.entry_rank, cfg.mixer_rank, cfg.mixer_layers) = (CORE, s, h, 3, 2, vec![3, 4]);
        let slots = cfg.slots();
        let entry = Entry {
            norm_s: rnd(&mut seed, sd, 0.3),
            norm_a: rnd(&mut seed, sd, 0.3),
            a: rnd(&mut seed, 3 * 2 * sd, 0.2),
            b: rnd(&mut seed, sd * 3, 0.2),
            g_state: gates(&mut seed, sd, slots, 1.0),
            g_mix: gates(&mut seed, sd, slots, 1.0),
        };
        let mixers = [3, 4]
            .iter()
            .map(|&l| CrossMixer {
                layer: l,
                norm: rnd(&mut seed, sd, 0.3),
                a: rnd(&mut seed, 2 * sd, 0.2),
                b: rnd(&mut seed, sd * 2, 0.2),
                gamma: gates(&mut seed, sd, slots, 1.0),
                dkappa: gates(&mut seed, sd, slots, 0.5),
            })
            .collect();
        LoopRef { cfg, entry, mixers, zero_lora_b: 0 }
    }

    fn kinds(m: &Model) -> Vec<LayerKind> {
        m.layers.iter().map(|l| if matches!(l.mixer, Mixer::Gdn(_)) { LayerKind::Gdn } else { LayerKind::Qsa }).collect()
    }

    fn plan(m: &Model, passes: u32) -> ExecutionPlan {
        let ple = m.layers.iter().position(|l| l.ple.is_some()).unwrap() as u32;
        ExecutionPlan::looped_kinds(&kinds(m), ple, CORE, passes).unwrap()
    }

    fn streams(m: &Model, toks: &[i64]) -> Vec<f64> {
        let rows: Vec<f64> = toks.iter().flat_map(|&t| m.embed[t as usize * m.hidden..(t as usize + 1) * m.hidden].iter().copied()).collect();
        embed_streams(&rows, m.dims())
    }

    /// Final streams and per-visit outputs of the looped run.
    fn run(m: &Model, lr: &LoopRef, passes: u32, toks: &[i64], ab: Ablation) -> (Vec<f64>, Vec<Vec<f64>>) {
        let p = plan(m, passes);
        let mut x = streams(m, toks);
        let mut st = ModelState::new(p.visits.len());
        let (outs, _) = lr.run(&p, |i| Ok(Cow::Borrowed(&m.layers[i])), m.dims(), &mut st, &mut x, toks, ab).unwrap();
        (x, outs)
    }

    /// The device loop's gates: T = 1 has none; T = 2 folds slot (0, 0); T = 3 folds (0, 1) for pass 1
    /// and (1, 0) for pass 2 (the slots R00 found in the released sidecars); each value is tanh of the
    /// f64 fold, rounded once.
    #[test]
    fn folded_tanh_slots() {
        let fx = Fx::load();
        let m = fx.model();
        let lr = fixture_loop(&m);
        let f1 = lr.folded_tanh(1);
        assert!(f1.state.is_empty() && f1.gamma.iter().all(Vec::is_empty));
        let want = |g: &Gates, p: usize, r: usize| g.fold(p, r).iter().map(|v| v.tanh() as f32).collect::<Vec<f32>>();
        let f2 = lr.folded_tanh(2);
        assert_eq!(f2.state, vec![want(&lr.entry.g_state, 0, 0)]);
        let f3 = lr.folded_tanh(3);
        assert_eq!(f3.mix, vec![want(&lr.entry.g_mix, 0, 1), want(&lr.entry.g_mix, 1, 0)]);
        assert_eq!(f3.dkappa[1], vec![want(&lr.mixers[1].dkappa, 0, 1), want(&lr.mixers[1].dkappa, 1, 0)]);
        assert_ne!(f3.state[0], f3.state[1]);
        // Passes past the trained range reuse the clamped slot 1.
        let f5 = lr.folded_tanh(5);
        assert_eq!(f5.gamma[0][3], want(&lr.mixers[0].gamma, 1, 0));
        assert_eq!(f5.gamma[0][1], want(&lr.mixers[0].gamma, 1, 1));
        // LQ-R02's wrong folds: the flipped rem row, and the base alone.
        let w3 = lr.folded_tanh_wrong(3, true);
        assert_eq!(w3.mix, vec![want(&lr.entry.g_mix, 0, 0), want(&lr.entry.g_mix, 1, 1)]);
        assert_ne!(w3.mix, f3.mix);
        let b3 = lr.folded_tanh_wrong(3, false);
        let base: Vec<f32> = lr.mixers[1].gamma.base.iter().map(|v| v.tanh() as f32).collect();
        assert_eq!(b3.gamma[1], vec![base.clone(), base]);
        assert_ne!(b3.state, f3.state);
    }

    /// T = 1 is the trunk, bit for bit, whatever the loop weights.
    #[test]
    fn t1_is_the_trunk() {
        let fx = Fx::load();
        let (m, toks) = (fx.model(), fx.tokens());
        let lr = fixture_loop(&m);
        let mut x = streams(&m, &toks);
        let (outs, _) = forward_layers(|i| Ok(Cow::Borrowed(&m.layers[i])), m.layers.len(), m.dims(), &mut m.new_state(), &mut x, &toks).unwrap();
        let (y, vouts) = run(&m, &lr, 1, &toks, Ablation::None);
        assert_eq!((y, vouts), (x, outs));
    }

    /// With the entry and mixers ablated, a second pass from the anchor with state of its own repeats
    /// pass 0 exactly, so T = 2 equals T = 1. Sharing pass 0's state instead (the bug the plan's slots
    /// prevent) changes the output.
    #[test]
    fn anchor_only_t2_is_t1_and_state_is_per_pass() {
        let fx = Fx::load();
        let (m, toks) = (fx.model(), fx.tokens());
        let lr = fixture_loop(&m);
        let (t1, _) = run(&m, &lr, 1, &toks, Ablation::None);
        let (t2, outs) = run(&m, &lr, 2, &toks, Ablation::AnchorOnly);
        assert_eq!(t2, t1);
        for l in CORE {
            assert_eq!(outs[l as usize], outs[(l + 3) as usize], "layer {l}: pass 1 differs from pass 0");
        }
        let n = m.layers.len();
        let shared: Vec<(usize, usize)> = (0..5).chain(2..5).chain(5..n).map(|l| (l, l)).collect();
        let mut x = streams(&m, &toks);
        let mut st = m.new_state();
        let (o, _) = forward_visits(|i| Ok(Cow::Borrowed(&m.layers[i])), &shared[..2], m.dims(), &mut st, &mut x, &toks).unwrap();
        let anchor = o[1].clone();
        forward_visits(|i| Ok(Cow::Borrowed(&m.layers[i])), &shared[2..5], m.dims(), &mut st, &mut x, &toks).unwrap();
        x.copy_from_slice(&anchor);
        forward_visits(|i| Ok(Cow::Borrowed(&m.layers[i])), &shared[5..], m.dims(), &mut st, &mut x, &toks).unwrap();
        assert_ne!(x, t1);
    }

    /// T = 2 and 3 change the output; a sequence split into chunks gives the same streams and state.
    #[test]
    fn looped_passes_act_and_stream() {
        let fx = Fx::load();
        let (m, toks) = (fx.model(), fx.tokens());
        let lr = fixture_loop(&m);
        let (t1, _) = run(&m, &lr, 1, &toks, Ablation::None);
        let (t2, _) = run(&m, &lr, 2, &toks, Ablation::None);
        let (t3, outs) = run(&m, &lr, 3, &toks, Ablation::None);
        assert!(t3.iter().chain(&t2).all(|v| v.is_finite()));
        assert!(t2 != t1 && t3 != t1 && t3 != t2);
        assert_eq!(outs.len(), m.layers.len() + 2 * CORE.len());
        let p = plan(&m, 3);
        let mut st = ModelState::new(p.visits.len());
        let whole = {
            let mut x = streams(&m, &toks);
            lr.run(&p, |i| Ok(Cow::Borrowed(&m.layers[i])), m.dims(), &mut st, &mut x, &toks, Ablation::None).unwrap();
            x
        };
        assert_eq!(whole, t3);
        for split in [1usize, 3, 5] {
            let mut s2 = ModelState::new(p.visits.len());
            let mut got = Vec::new();
            for c in toks.chunks(split) {
                let mut x = streams(&m, c);
                lr.run(&p, |i| Ok(Cow::Borrowed(&m.layers[i])), m.dims(), &mut s2, &mut x, c, Ablation::None).unwrap();
                got.extend(x);
            }
            assert_eq!(got, whole, "chunks of {split}");
            assert_eq!(s2, st, "state after chunks of {split}");
        }
    }

    /// Zero gates are the identity; a saturated state gate makes the entry `ŝ`, whose streams carry the
    /// anchor's RMS under rms_match and not under mul_ref_rms (the negative control); the mixer with
    /// tanh(δκ) = -1, tanh(γ) = 1 is its rescaled low-rank term, with the input's per-stream RMS.
    #[test]
    fn entry_and_mixer_formulas() {
        let (s, h) = (4usize, 16usize);
        let sd = s * h;
        let mut seed = 7;
        let fixed = |v: f64| Gates { base: vec![v; sd], pass: vec![0.0; 7 * sd], rem: vec![0.0; 7 * sd] };
        let (a, sv) = (rnd(&mut seed, sd, 2.0), rnd(&mut seed, sd, 5.0));
        let mut e =
            Entry { norm_s: rnd(&mut seed, sd, 0.5), norm_a: rnd(&mut seed, sd, 0.5), a: rnd(&mut seed, 2 * 2 * sd, 0.3), b: rnd(&mut seed, sd * 2, 0.3), g_state: fixed(0.0), g_mix: fixed(0.0) };
        assert_eq!(e.forward(&a, &sv, h, (0, 0), SHatMode::RmsMatch), a);
        e.g_state = fixed(50.0);
        let raw_rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-5 * y.abs();
        let y = e.forward(&a, &sv, h, (0, 0), SHatMode::RmsMatch);
        let z = e.forward(&a, &sv, h, (0, 0), SHatMode::MulRefRms);
        for g in 0..s {
            let (yg, zg, ag) = (&y[g * h..(g + 1) * h], &z[g * h..(g + 1) * h], &a[g * h..(g + 1) * h]);
            assert!(near(raw_rms(yg), raw_rms(ag)), "stream {g}: {} vs {}", raw_rms(yg), raw_rms(ag));
            assert!(!near(raw_rms(zg), raw_rms(ag)), "stream {g}: mul_ref_rms should not match the anchor's RMS");
            assert!(yg.iter().zip(zg).all(|(p, q)| p * q > 0.0), "stream {g}: same direction, other scale");
        }
        // Scaling the previous exit changes neither mode (both norm it first).
        let sv7: Vec<f64> = sv.iter().map(|v| 7.0 * v).collect();
        let y7 = e.forward(&a, &sv7, h, (0, 0), SHatMode::RmsMatch);
        assert!(y.iter().zip(&y7).all(|(p, q)| (p - q).abs() <= 1e-9 * p.abs().max(1.0)));
        // The low-rank term alone: gs = 0, gm saturated.
        e.g_state = fixed(0.0);
        e.g_mix = fixed(50.0);
        let d = e.forward(&a, &sv, h, (0, 0), SHatMode::RmsMatch);
        let dd: Vec<f64> = d.iter().zip(&a).map(|(p, q)| p - q).collect();
        for g in 0..s {
            assert!(near(raw_rms(&dd[g * h..(g + 1) * h]), raw_rms(&a[g * h..(g + 1) * h])), "stream {g}");
        }
        let mut mx = CrossMixer { layer: 0, norm: rnd(&mut seed, sd, 0.5), a: rnd(&mut seed, 2 * sd, 0.3), b: rnd(&mut seed, sd * 2, 0.3), gamma: fixed(0.0), dkappa: fixed(0.0) };
        assert_eq!(mx.forward(&a, &sv, h, (0, 0)), a);
        mx.dkappa = fixed(50.0);
        assert_eq!(mx.forward(&a, &sv, h, (0, 0)), a.iter().map(|v| v + v).collect::<Vec<_>>());
        (mx.dkappa, mx.gamma) = (fixed(-50.0), fixed(50.0));
        let o = mx.forward(&a, &sv, h, (0, 0));
        for g in 0..s {
            assert!(near(raw_rms(&o[g * h..(g + 1) * h]), raw_rms(&a[g * h..(g + 1) * h])), "mixer stream {g}");
        }
        // Each stream of the source is normed on its own, so eps moves the streams' scales apart by about
        // eps / ms(m) and the rank mixes them: invariant to ~1e-7, not to rounding.
        let o7 = mx.forward(&a, &sv7, h, (0, 0));
        assert!(o.iter().zip(&o7).all(|(p, q)| (p - q).abs() <= 1e-6 * p.abs().max(1.0)));
    }

    /// The gate slots: `(p - 1, T - 1 - p)` clamped to the trained range; the fold adds base, pass, rem.
    #[test]
    fn pass_slots_and_fold() {
        let mut c = LoopConfig::from_value(&release_cfg()).unwrap();
        assert_eq!((c.slots(), c.s_hat, c.core.clone(), c.mixer_layers.clone()), (7, SHatMode::RmsMatch, 12..28, vec![15, 19, 23, 27]));
        assert_eq!((c.pass_indices(1, 2), c.pass_indices(1, 3), c.pass_indices(2, 3)), ((0, 0), (0, 1), (1, 0)));
        assert_eq!((c.pass_indices(1, 5), c.pass_indices(2, 5), c.pass_indices(4, 5)), ((0, 1), (1, 1), (1, 0)));
        c.max_trained_passes = 2;
        assert_eq!(c.pass_indices(2, 3), (0, 0));
        c.max_trained_passes = 20;
        assert_eq!(c.pass_indices(7, 8), (6, 0));
        let g = Gates { base: vec![1.0, 2.0], pass: vec![10.0, 20.0, 30.0, 40.0], rem: vec![100.0, 200.0, 300.0, 400.0] };
        assert_eq!(g.fold(1, 0), vec![131.0, 242.0]);
    }

    #[test]
    fn config_refusals() {
        let ok = release_cfg();
        assert!(LoopConfig::from_value(&json!({"loop_config": ok.clone()})).is_ok());
        for (k, v, want) in [
            ("mixer_source", json!("layer_tap"), "core_exit"),
            ("delta_rms_match", json!(false), "delta_rms_match"),
            ("loop_cd_omega", json!(0.15), "LoopCD"),
            ("s_hat_mode", json!("other"), "s_hat_mode"),
            ("mixer_layers", json!([15, 19, 23, 28]), "inside the core"),
            ("mixer_layers", json!([19, 15]), "strictly increasing"),
            ("core_start", json!(0), "core_start"),
            ("per_pass_conditioning", json!(false), "per_pass_conditioning"),
            ("max_passes", json!(1), "passes"),
        ] {
            let mut c = ok.clone();
            c[k] = v;
            let e = LoopConfig::from_value(&c).unwrap_err();
            assert!(e.contains(want), "{k}: {e}");
        }
    }
}
