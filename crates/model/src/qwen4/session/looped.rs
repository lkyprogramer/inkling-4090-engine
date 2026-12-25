// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The looped trunk: its adapters, and faults to test it with.

use super::*;

/// LQ-R02 negative controls: deliberate defects of the looped trunk, each of which the R02 gates must
/// catch (`None` runs the loop as checked by R01, bit for bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoopFault {
    #[default]
    None,
    /// The gates of each extra pass folded with the other remaining-passes row.
    Rem,
    /// The gates without their pass and rem rows (the unfolded base).
    Unfolded,
    /// The entry and mixer norms scale by `w` instead of `1 + w`.
    Norm,
    /// No cross-pass mixers.
    NoMix,
    /// An extra-pass visit runs on the state of its weight layer's trunk visit.
    Shared,
}

impl LoopFault {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "none" => Self::None,
            "rem" => Self::Rem,
            "unfolded" => Self::Unfolded,
            "norm" => Self::Norm,
            "nomix" => Self::NoMix,
            "shared" => Self::Shared,
            _ => return None,
        })
    }
}

/// LQ-R01: a looped trunk of fixed T on the device: the workspace entry and the cross-pass mixers of
/// a checked [`LoopRef`] (F32 low-rank matrices on the f32 GEMV, norms in the `1 + w` form), the
/// gates of each extra pass folded and through tanh on the host ([`LoopRef::folded_tanh`]).
pub struct LoopWeights {
    pub core: Range<u32>,
    pub passes: u32,
    pub fault: LoopFault,
    s_hat: SHatMode,
    norm_s: DeviceBuffer<f32>,
    norm_a: DeviceBuffer<f32>,
    entry_a: GemvMatrix,
    entry_b: GemvMatrix,
    /// Per extra pass (index p - 1).
    tgs: Vec<DeviceBuffer<f32>>,
    tgm: Vec<DeviceBuffer<f32>>,
    pub(super) mixers: Vec<LoopMixer>,
}

pub(super) struct LoopMixer {
    pub(super) layer: u32,
    pub(super) norm: DeviceBuffer<f32>,
    pub(super) a: GemvMatrix,
    pub(super) b: GemvMatrix,
    pub(super) tg: Vec<DeviceBuffer<f32>>,
    tdk: Vec<DeviceBuffer<f32>>,
}

impl LoopWeights {
    /// The loop of `lr` at `passes` (1 ..= max_passes; 1 runs the trunk through the looped plan).
    pub fn upload(ctx: &Arc<Context>, lr: &LoopRef, passes: u32) -> Result<Self> {
        Self::upload_with(ctx, lr, passes, LoopFault::None)
    }

    /// [`Self::upload`] with an LQ-R02 negative control built in (`LoopFault::None`: the same upload).
    pub fn upload_with(ctx: &Arc<Context>, lr: &LoopRef, passes: u32, fault: LoopFault) -> Result<Self> {
        let c = &lr.cfg;
        if passes == 0 || passes > c.max_passes {
            return Err(bad(format!("loop: {passes} passes, the checkpoint allows 1..={}", c.max_passes)));
        }
        let f = match fault {
            LoopFault::Rem => lr.folded_tanh_wrong(passes, true),
            LoopFault::Unfolded => lr.folded_tanh_wrong(passes, false),
            _ => lr.folded_tanh(passes),
        };
        let v = |x: &[f32]| -> Result<DeviceBuffer<f32>> {
            let mut b = DeviceBuffer::<f32>::zeroed(ctx, x.len())?;
            b.copy_from_slice(x)?;
            Ok(b)
        };
        let norm = |w: &[f64]| v(&w.iter().map(|x| if fault == LoopFault::Norm { *x as f32 } else { (1.0 + x) as f32 }).collect::<Vec<f32>>());
        let mat = |w: &[f64], n: usize, k: usize| -> Result<GemvMatrix> {
            if w.len() != n * k {
                return Err(bad(format!("loop matrix of {} values, expected {n} x {k}", w.len())));
            }
            let raw: Vec<u8> = w.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
            GemvMatrix::upload(ctx, GemvType::F32, n as u32, k as u32, 1, &raw, &[], None)
        };
        let sd = c.streams * c.hidden;
        let e = &lr.entry;
        Ok(Self {
            core: c.core.clone(),
            passes,
            fault,
            s_hat: c.s_hat,
            norm_s: norm(&e.norm_s)?,
            norm_a: norm(&e.norm_a)?,
            entry_a: mat(&e.a, c.entry_rank, 2 * sd)?,
            entry_b: mat(&e.b, sd, c.entry_rank)?,
            tgs: f.state.iter().map(|x| v(x)).collect::<Result<_>>()?,
            tgm: f.mix.iter().map(|x| v(x)).collect::<Result<_>>()?,
            mixers: lr
                .mixers
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    Ok(LoopMixer {
                        layer: m.layer,
                        norm: norm(&m.norm)?,
                        a: mat(&m.a, c.mixer_rank, sd)?,
                        b: mat(&m.b, sd, c.mixer_rank)?,
                        tg: f.gamma[i].iter().map(|x| v(x)).collect::<Result<_>>()?,
                        tdk: f.dkappa[i].iter().map(|x| v(x)).collect::<Result<_>>()?,
                    })
                })
                .collect::<Result<_>>()?,
        })
    }

    pub(super) fn rank(&self) -> usize {
        self.mixers.iter().map(|m| m.a.n).chain([self.entry_a.n]).max().unwrap_or(0) as usize
    }

    /// The workspace entry of extra pass `p` into `s.x`, from the anchor and the previous core exit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn entry(&self, ops: &Ops, st: &Stream, sp: &Qwen4Spec, s: &mut Scratch, ls: &mut LoopScratch, p: u32, nt: u32) -> Result<()> {
        let (h, stn, eps) = (sp.hidden, sp.hc.streams, super::super::loop_ref::EPS as f32);
        let (shw, t) = ((h * stn) as usize, nt as usize);
        // cat = [n_s(exit) | n_a(anchor)] per token.
        ops.q4.rms_groups(st, &ls.exit, shw, &self.norm_s, &mut ls.cat, 2 * shw, h, stn, eps, nt)?;
        let rest = ls.cat.len() - shw;
        ops.q4.rms_groups(st, &ls.anchor, shw, &self.norm_a, &mut ls.cat.view_mut(shw, rest)?, 2 * shw, h, stn, eps, nt)?;
        ops.q4.rms_match(st, &ls.cat, 2 * shw, &ls.anchor, shw, &mut ls.shat, shw, h, stn, eps, self.s_hat == SHatMode::MulRefRms, nt)?;
        mm(ops, st, &self.entry_a, &ls.cat, &mut ls.lr, t, &s.zero_ids)?;
        mm(ops, st, &self.entry_b, &ls.lr, &mut ls.delta, t, &s.zero_ids)?;
        ops.q4.rms_match_in_place(st, &mut ls.delta, shw, &ls.anchor, shw, h, stn, eps, nt)?;
        let i = (p - 1) as usize;
        ops.q4.loop_entry(st, &ls.anchor, &ls.shat, &ls.delta, &self.tgs[i], &self.tgm[i], &mut s.x, shw, t * shw)
    }

    /// Mixer `m` of extra pass `p` on `s.x`, from the previous core exit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mix(&self, m: &LoopMixer, ops: &Ops, st: &Stream, sp: &Qwen4Spec, s: &mut Scratch, ls: &mut LoopScratch, p: u32, nt: u32) -> Result<()> {
        let (h, stn, eps) = (sp.hidden, sp.hc.streams, super::super::loop_ref::EPS as f32);
        let (shw, t) = ((h * stn) as usize, nt as usize);
        ops.q4.rms_groups(st, &ls.exit, shw, &m.norm, &mut ls.shat, shw, h, stn, eps, nt)?;
        mm(ops, st, &m.a, &ls.shat, &mut ls.lr, t, &s.zero_ids)?;
        mm(ops, st, &m.b, &ls.lr, &mut ls.delta, t, &s.zero_ids)?;
        ops.q4.rms_match_in_place(st, &mut ls.delta, shw, &s.x, shw, h, stn, eps, nt)?;
        let i = (p - 1) as usize;
        ops.q4.loop_mix(st, &mut s.x, &ls.delta, &m.tdk[i], &m.tg[i], shw, t * shw)
    }
}

/// Per-launch buffers of the loop (`[tmax][...]`): the anchor (streams after the prelude), the
/// previous pass's core exit (both copied at a core-start visit's input), the entry's concatenated norms, the low-rank row, the rescaled delta and `ŝ` (also the
/// mixers' normalised input).
pub(super) struct LoopScratch {
    pub(super) anchor: DeviceBuffer<f32>,
    pub(super) exit: DeviceBuffer<f32>,
    pub(super) cat: DeviceBuffer<f32>,
    pub(super) lr: DeviceBuffer<f32>,
    pub(super) delta: DeviceBuffer<f32>,
    pub(super) shat: DeviceBuffer<f32>,
}
