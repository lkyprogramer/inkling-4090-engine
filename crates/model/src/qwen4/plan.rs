// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The static execution plan of the Qwen4 trunk: one visit per weight layer (`pass` 0 only), its
//! state slot within its kind, where the PLE output is injected, the order of the stages inside a
//! visit, and which visit writes each draft feature. Weight layer, visit and state slot are
//! separate ids so a later looped variant can visit one weight layer twice without implying shared
//! state. The fingerprint keys graphs and receipts.
//!
//! A draft's config names target layer ids, but which tensor a feature is read from (and so which
//! layer it is taken at) is a property of how that draft was trained, not of the target: two
//! published drafts of the same target family read different tensors (see `TapStyle`). The plan
//! therefore keeps the config ids as given and records the resolved visit and stage separately.

use super::config::{LayerKind, Qwen4Spec};
use std::ops::Range;

/// Which target tensor a draft feature is read from, for config layer id `k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapStyle {
    /// The input of layer `k + 1`'s attention: the gated mix of the four streams, taken after
    /// that layer's PLE add when it has one, before attention runs. The tensor attention consumes.
    NextAttnInput,
    /// Layer `k`'s completed output (after its FFN inject), averaged over the four streams.
    OutputStreamMean,
}

impl TapStyle {
    pub fn name(self) -> &'static str {
        match self {
            TapStyle::NextAttnInput => "next_attn_input",
            TapStyle::OutputStreamMean => "output_stream_mean",
        }
    }
}

/// The draft side of the plan: its config ids in feature order, and the style it was trained with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftTaps {
    pub config_layer_ids: Vec<u32>,
    pub style: TapStyle,
}

impl DraftTaps {
    /// The visit (weight layer, pass 0) that writes each feature slot, in feature order.
    pub fn tap_layer_ids(&self) -> Vec<u32> {
        let shift = match self.style {
            TapStyle::NextAttnInput => 1,
            TapStyle::OutputStreamMean => 0,
        };
        self.config_layer_ids.iter().map(|&k| k + shift).collect()
    }
}

/// Where in a visit a feature is copied out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapPoint {
    /// Right after `Stage::AttnMix`, before attention reuses or the FFN mix overwrites the buffer.
    AttnInput,
    /// After `Stage::FfnInject`: the mean of the four streams.
    OutputStreamMean,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tap {
    /// Position in the draft feature list; columns `slot * hidden .. (slot + 1) * hidden`.
    pub slot: u32,
    pub point: TapPoint,
}

/// The stages of one visit, in execution order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    PleAdd,
    AttnMix,
    Tap(Tap),
    Mixer(LayerKind),
    AttnInject,
    FfnMix,
    Moe,
    FfnInject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Visit {
    pub visit: u32,
    pub weight_layer: u32,
    pub kind: LayerKind,
    /// Index among the visits of the same kind (GDN state slot or QSA KV slot).
    pub state_slot: u32,
    pub ple_inject: bool,
    /// The draft feature this visit writes, if any.
    pub tap: Option<Tap>,
}

impl Visit {
    pub fn stages(&self) -> Vec<Stage> {
        let mut out = Vec::with_capacity(9);
        if self.ple_inject {
            out.push(Stage::PleAdd);
        }
        out.push(Stage::AttnMix);
        if let Some(t) = self.tap.filter(|t| t.point == TapPoint::AttnInput) {
            out.push(Stage::Tap(t));
        }
        out.extend([Stage::Mixer(self.kind), Stage::AttnInject, Stage::FfnMix, Stage::Moe, Stage::FfnInject]);
        if let Some(t) = self.tap.filter(|t| t.point == TapPoint::OutputStreamMean) {
            out.push(Stage::Tap(t));
        }
        out
    }
}

/// The state a session allocates for a plan ([`ExecutionPlan::check`]): GDN and QSA state slots,
/// and PLE conv histories (one per PLE visit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanSlots {
    pub gdn: usize,
    pub qsa: usize,
    pub ple: usize,
}

/// One feature copy: `visit` writes columns `cols` of the per-token feature row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapWrite {
    pub visit: u32,
    pub slot: u32,
    pub point: TapPoint,
    pub cols: (usize, usize),
}

#[derive(Debug, Clone)]
pub struct ExecutionPlan {
    pub visits: Vec<Visit>,
    pub draft: Option<DraftTaps>,
}

impl ExecutionPlan {
    /// `draft`: the draft's config ids (strictly increasing, the feature and capture order) and
    /// its tap style; `None` for a plan without a draft.
    pub fn trunk(s: &Qwen4Spec, draft: Option<&DraftTaps>) -> Result<Self, String> {
        let n = s.n_layers();
        let taps = match draft {
            None => Vec::new(),
            Some(d) => {
                let ids = &d.config_layer_ids;
                if ids.is_empty() {
                    return Err("draft lists no target layer".into());
                }
                for (i, &k) in ids.iter().enumerate() {
                    if k >= n.saturating_sub(1) {
                        return Err(format!("tap {i} = layer {k}: must be below the last layer {}", n - 1));
                    }
                    if i > 0 && ids[i - 1] >= k {
                        return Err(format!("tap {i} = layer {k}: config ids must be strictly increasing"));
                    }
                }
                d.tap_layer_ids()
            }
        };
        let point = match draft.map(|d| d.style) {
            Some(TapStyle::OutputStreamMean) => TapPoint::OutputStreamMean,
            _ => TapPoint::AttnInput,
        };
        let (mut g, mut q) = (0, 0);
        let visits = s
            .layers
            .iter()
            .enumerate()
            .map(|(l, &kind)| {
                let slot = match kind {
                    LayerKind::Gdn => {
                        g += 1;
                        g - 1
                    }
                    LayerKind::Qsa => {
                        q += 1;
                        q - 1
                    }
                };
                let l = l as u32;
                let tap = taps.iter().position(|&t| t == l).map(|p| Tap { slot: p as u32, point });
                Visit { visit: l, weight_layer: l, kind, state_slot: slot, ple_inject: l == s.ple.layer, tap }
            })
            .collect();
        Ok(Self { visits, draft: draft.cloned() })
    }

    /// LQ-R00: the looped trunk. Layers `0..core.end` (the prelude and the first pass of the core),
    /// the core again for each further pass, then the coda `core.end..`. The visits of the first pass
    /// and of the coda keep their trunk state slots; every visit of a further pass gets a GDN or QSA
    /// slot of its own after them. PLE is injected once, so the PLE layer must lie outside the core.
    /// `passes = 1` is the trunk itself (same visits, same fingerprint). No draft taps.
    pub fn looped(s: &Qwen4Spec, core: Range<u32>, passes: u32) -> Result<Self, String> {
        Self::looped_kinds(&s.layers, s.ple.layer, core, passes)
    }

    pub(crate) fn looped_kinds(kinds: &[LayerKind], ple_layer: u32, core: Range<u32>, passes: u32) -> Result<Self, String> {
        let n = kinds.len() as u32;
        if passes == 0 {
            return Err("a looped plan needs at least one pass".into());
        }
        if core.start == 0 || core.start >= core.end || core.end > n {
            return Err(format!("core {}..{}: must be a non-empty range inside 1..{n}", core.start, core.end));
        }
        if core.contains(&ple_layer) {
            return Err(format!("PLE layer {ple_layer} is inside the core {}..{}: a PLE add on every pass is not modelled", core.start, core.end));
        }
        let (mut g, mut q) = (0u32, 0u32);
        let trunk_slot: Vec<u32> = kinds
            .iter()
            .map(|k| {
                let c = if *k == LayerKind::Gdn { &mut g } else { &mut q };
                *c += 1;
                *c - 1
            })
            .collect();
        let order = (0..core.end).map(|l| (l, false)).chain((1..passes).flat_map(|_| core.clone().map(|l| (l, true)))).chain((core.end..n).map(|l| (l, false)));
        let visits = order
            .enumerate()
            .map(|(i, (l, extra))| {
                let kind = kinds[l as usize];
                let state_slot = if extra {
                    let c = if kind == LayerKind::Gdn { &mut g } else { &mut q };
                    *c += 1;
                    *c - 1
                } else {
                    trunk_slot[l as usize]
                };
                Visit { visit: i as u32, weight_layer: l, kind, state_slot, ple_inject: l == ple_layer, tap: None }
            })
            .collect();
        Ok(Self { visits, draft: None })
    }

    /// The pass a visit belongs to: how many earlier visits read the same weight layer.
    pub fn pass_of(&self, visit: usize) -> u32 {
        let l = self.visits[visit].weight_layer;
        self.visits[..visit].iter().filter(|v| v.weight_layer == l).count() as u32
    }

    /// Checks the plan against the spec before a session runs it, and returns the state it needs:
    /// visit ids are 0, 1, ... in order; every visit's weight layer exists and has the visit's kind;
    /// within each kind the state slots are 0..count, each owned by exactly one visit (a looped plan
    /// may visit a weight layer twice, but two visits never share recurrent or KV state implicitly);
    /// PLE is injected only on the PLE weight layer.
    pub fn check(&self, s: &Qwen4Spec) -> Result<PlanSlots, String> {
        let mut owned: [Vec<bool>; 2] = [Vec::new(), Vec::new()];
        let mut ple = 0;
        for (i, v) in self.visits.iter().enumerate() {
            if v.visit as usize != i {
                return Err(format!("visit {i} has id {}", v.visit));
            }
            let kind = *s.layers.get(v.weight_layer as usize).ok_or_else(|| format!("visit {i}: weight layer {} of {}", v.weight_layer, s.layers.len()))?;
            if kind != v.kind {
                return Err(format!("visit {i}: kind {:?}, but weight layer {} is {kind:?}", v.kind, v.weight_layer));
            }
            let o = &mut owned[matches!(v.kind, LayerKind::Qsa) as usize];
            let slot = v.state_slot as usize;
            if o.len() <= slot {
                o.resize(slot + 1, false);
            }
            if std::mem::replace(&mut o[slot], true) {
                return Err(format!("visit {i}: {:?} state slot {slot} is already owned by another visit", v.kind));
            }
            if v.ple_inject {
                if v.weight_layer != s.ple.layer {
                    return Err(format!("visit {i}: PLE on weight layer {}, the PLE layer is {}", v.weight_layer, s.ple.layer));
                }
                ple += 1;
            }
        }
        for (name, o) in [("GDN", &owned[0]), ("QSA", &owned[1])] {
            if let Some(j) = o.iter().position(|&x| !x) {
                return Err(format!("{name} state slot {j} has no visit"));
            }
        }
        Ok(PlanSlots { gdn: owned[0].len(), qsa: owned[1].len(), ple })
    }

    /// Every feature copy in execution order, with the columns it owns in a row of
    /// `n_taps * hidden` values.
    pub fn tap_writes(&self, hidden: usize) -> Vec<TapWrite> {
        self.visits
            .iter()
            .flat_map(|v| v.stages().into_iter().map(move |st| (v.visit, st)))
            .filter_map(|(visit, st)| match st {
                Stage::Tap(t) => Some(TapWrite { visit, slot: t.slot, point: t.point, cols: (t.slot as usize * hidden, (t.slot as usize + 1) * hidden) }),
                _ => None,
            })
            .collect()
    }

    /// FNV-1a 64 over every field of every visit and the draft's config ids and style.
    pub fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |x: u64| {
            for b in x.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for v in &self.visits {
            eat(v.visit as u64);
            eat(v.weight_layer as u64);
            eat(matches!(v.kind, LayerKind::Qsa) as u64);
            eat(v.state_slot as u64);
            eat(v.ple_inject as u64);
            eat(v.tap.map_or(u64::MAX, |t| t.slot as u64));
            eat(v.tap.map_or(u64::MAX, |t| t.point as u64));
        }
        match &self.draft {
            None => eat(u64::MAX),
            Some(d) => {
                eat(d.style as u64);
                eat(d.config_layer_ids.len() as u64);
                d.config_layer_ids.iter().for_each(|&k| eat(k as u64));
            }
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::config::tests::release;

    const DFLASH2: [u32; 5] = [19, 23, 27, 31, 35];

    fn draft(ids: &[u32], style: TapStyle) -> DraftTaps {
        DraftTaps { config_layer_ids: ids.to_vec(), style }
    }

    #[test]
    fn release_trunk() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let p = ExecutionPlan::trunk(&s, None).unwrap();
        assert_eq!(p.visits.len(), 40);
        assert_eq!(p.visits[3].kind, LayerKind::Qsa);
        assert_eq!((p.visits[39].state_slot, p.visits[38].state_slot), (9, 29));
        assert!(p.visits[1].ple_inject && p.visits.iter().filter(|v| v.ple_inject).count() == 1);
        assert!(p.visits.iter().all(|v| v.tap.is_none()) && p.tap_writes(2048).is_empty());
    }

    /// Config ids stay as the draft gives them; the next-input style writes at layer k + 1.
    #[test]
    fn dflash2_ids_resolve_per_style() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let next = draft(&DFLASH2, TapStyle::NextAttnInput);
        let mean = draft(&DFLASH2, TapStyle::OutputStreamMean);
        assert_eq!(next.tap_layer_ids(), [20, 24, 28, 32, 36]);
        assert_eq!(mean.tap_layer_ids(), DFLASH2);
        let pn = ExecutionPlan::trunk(&s, Some(&next)).unwrap();
        let pm = ExecutionPlan::trunk(&s, Some(&mean)).unwrap();
        assert_eq!(pn.draft.as_ref().unwrap().config_layer_ids, DFLASH2);
        assert_eq!(pn.visits[28].tap, Some(Tap { slot: 2, point: TapPoint::AttnInput }));
        assert_eq!(pn.visits[27].tap, None);
        assert_eq!(pm.visits[27].tap, Some(Tap { slot: 2, point: TapPoint::OutputStreamMean }));
        assert_eq!(pm.visits[28].tap, None);
        assert_ne!(pn.fingerprint(), pm.fingerprint());
        let other = ExecutionPlan::trunk(&s, Some(&draft(&[19, 23, 27, 31, 34], TapStyle::NextAttnInput))).unwrap();
        assert_ne!(pn.fingerprint(), other.fingerprint());
    }

    /// Each slot is written once, in feature order, into its own columns; together they cover the row.
    #[test]
    fn tap_writes_own_disjoint_columns_in_order() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let h = s.hidden as usize;
        for style in [TapStyle::NextAttnInput, TapStyle::OutputStreamMean] {
            let d = draft(&DFLASH2, style);
            let w = ExecutionPlan::trunk(&s, Some(&d)).unwrap().tap_writes(h);
            assert_eq!(w.iter().map(|x| x.slot).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
            assert_eq!(w.iter().map(|x| x.visit).collect::<Vec<_>>(), d.tap_layer_ids());
            assert!(w.windows(2).all(|p| p[0].visit < p[1].visit && p[0].cols.1 == p[1].cols.0));
            assert_eq!((w[0].cols.0, w[4].cols.1), (0, 5 * h));
        }
    }

    /// The attention-input copy sits after the PLE add and the mix, before the mixer and before the
    /// FFN mix can overwrite the mixed buffer; the output copy comes last.
    #[test]
    fn tap_stage_order() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let pos = |st: &[Stage], f: &dyn Fn(&Stage) -> bool| st.iter().position(f).unwrap();
        // Config id 0 with the next-input style taps the PLE layer (zero-based 1).
        let p = ExecutionPlan::trunk(&s, Some(&draft(&[0, 19], TapStyle::NextAttnInput))).unwrap();
        let st = p.visits[1].stages();
        let tap = pos(&st, &|x| matches!(x, Stage::Tap(_)));
        assert!(pos(&st, &|x| *x == Stage::PleAdd) < pos(&st, &|x| *x == Stage::AttnMix));
        assert_eq!(tap, pos(&st, &|x| *x == Stage::AttnMix) + 1);
        assert!(tap < pos(&st, &|x| matches!(x, Stage::Mixer(_))) && tap < pos(&st, &|x| *x == Stage::FfnMix));
        assert_eq!(p.visits[20].stages()[1], Stage::Tap(Tap { slot: 1, point: TapPoint::AttnInput }));
        let p = ExecutionPlan::trunk(&s, Some(&draft(&DFLASH2, TapStyle::OutputStreamMean))).unwrap();
        let st = p.visits[19].stages();
        assert_eq!(st.last(), Some(&Stage::Tap(Tap { slot: 0, point: TapPoint::OutputStreamMean })));
        assert_eq!(st[st.len() - 2], Stage::FfnInject);
        assert!(p.visits[20].stages().iter().all(|x| !matches!(x, Stage::Tap(_))));
    }

    /// The trunk needs 30 GDN slots, 10 QSA slots and one PLE history; shared or orphaned slots,
    /// kind mismatches, a PLE visit elsewhere and a missing weight layer are rejected; a second visit
    /// of a weight layer with a state slot of its own is accepted (the shape of a looped plan).
    #[test]
    fn check_trunk_and_rejections() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let p = ExecutionPlan::trunk(&s, None).unwrap();
        assert_eq!(p.check(&s), Ok(PlanSlots { gdn: 30, qsa: 10, ple: 1 }));
        let bad = |f: &dyn Fn(&mut ExecutionPlan), want: &str| {
            let mut q = p.clone();
            f(&mut q);
            let e = q.check(&s).unwrap_err();
            assert!(e.contains(want), "{e}");
        };
        bad(&|q| q.visits[5].state_slot = q.visits[4].state_slot, "already owned");
        bad(&|q| q.visits[3].kind = LayerKind::Gdn, "but weight layer 3");
        bad(&|q| q.visits[2].ple_inject = true, "PLE on weight layer 2");
        bad(&|q| q.visits[7].weight_layer = 40, "weight layer 40 of 40");
        bad(&|q| q.visits[39].state_slot = 10, "QSA state slot 9 has no visit");
        bad(&|q| q.visits[6].visit = 7, "visit 6 has id 7");
        let mut q = p.clone();
        let mut v = q.visits[15];
        assert_eq!(v.kind, LayerKind::Qsa);
        (v.visit, v.state_slot) = (40, 10);
        q.visits.push(v);
        assert_eq!(q.check(&s), Ok(PlanSlots { gdn: 30, qsa: 11, ple: 1 }));
        assert_ne!(q.fingerprint(), p.fingerprint());
    }

    /// LQ-R00: 40 + 16 (T - 1) visits in prelude / core x T / coda order; trunk visits keep their
    /// slots, extra passes own new ones; PLE once; T = 1 is the trunk, fingerprint included; core
    /// ranges the reference cannot run are refused.
    #[test]
    fn looped_visits_and_slots() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let trunk = ExecutionPlan::trunk(&s, None).unwrap();
        let t1 = ExecutionPlan::looped(&s, 12..28, 1).unwrap();
        assert_eq!(t1.visits, trunk.visits);
        assert_eq!(t1.fingerprint(), trunk.fingerprint());
        for t in 2..=4u32 {
            let p = ExecutionPlan::looped(&s, 12..28, t).unwrap();
            let n = p.visits.len();
            assert_eq!(n as u32, 40 + 16 * (t - 1));
            assert_eq!(p.check(&s), Ok(PlanSlots { gdn: (30 + 12 * (t - 1)) as usize, qsa: (10 + 4 * (t - 1)) as usize, ple: 1 }));
            let layers: Vec<u32> = p.visits.iter().map(|v| v.weight_layer).collect();
            let want: Vec<u32> = (0..28).chain((1..t).flat_map(|_| 12..28)).chain(28..40).collect();
            assert_eq!(layers, want);
            assert_eq!(&p.visits[..28], &trunk.visits[..28]);
            for (a, b) in p.visits[n - 12..].iter().zip(&trunk.visits[28..]) {
                assert_eq!((a.weight_layer, a.kind, a.state_slot, a.ple_inject), (b.weight_layer, b.kind, b.state_slot, b.ple_inject));
            }
            // Visit 28 is layer 12 (GDN) of pass 1, visit 31 layer 15 (QSA): the first new slots.
            assert_eq!((p.visits[28].weight_layer, p.visits[28].state_slot), (12, 30));
            assert_eq!((p.visits[31].weight_layer, p.visits[31].kind, p.visits[31].state_slot), (15, LayerKind::Qsa, 10));
            assert_eq!((p.pass_of(27), p.pass_of(28), p.pass_of(28 + 16 * (t as usize - 1) - 1), p.pass_of(n - 1)), (0, 1, t - 1, 0));
            assert!(p.visits.iter().all(|v| v.tap.is_none()) && p.visits.iter().filter(|v| v.ple_inject).count() == 1);
            assert_ne!(p.fingerprint(), trunk.fingerprint());
        }
        assert!(ExecutionPlan::looped(&s, 12..28, 0).is_err());
        assert!(ExecutionPlan::looped(&s, 0..28, 2).is_err());
        assert!(ExecutionPlan::looped(&s, 28..28, 2).is_err());
        assert!(ExecutionPlan::looped(&s, 12..41, 2).is_err());
        assert!(ExecutionPlan::looped(&s, 1..28, 2).unwrap_err().contains("PLE layer 1"));
    }

    #[test]
    fn draft_ids_rejected() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        for style in [TapStyle::NextAttnInput, TapStyle::OutputStreamMean] {
            let bads: [&[u32]; 6] = [&[], &[39], &[5, 5], &[23, 19], &[19, 40], &[u32::MAX]];
            for bad in bads {
                assert!(ExecutionPlan::trunk(&s, Some(&draft(bad, style))).is_err(), "{bad:?} {style:?}");
            }
            assert!(ExecutionPlan::trunk(&s, Some(&draft(&[38], style))).is_ok());
        }
    }
}
