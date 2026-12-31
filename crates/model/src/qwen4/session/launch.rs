// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! One launch of the network: its inputs, its graph, its kernels in order.

use super::*;

/// The kept blocks of the last QSA launch, per token, ascending.
fn kept_blocks(s: &Scratch, sp: &Qwen4Spec, t: usize) -> Result<Vec<Vec<u32>>> {
    if s.alias {
        return Err(bad("kept-block traces need ASTRAL_Q4_SCRATCH_ALIAS=0 (the MoE phase reuses the indexer's memory)".into()));
    }
    let kb = sp.qsa.block_topk() as usize;
    let (kept, nk) = (s.kept.to_vec_range(0, t * kb)?, s.nkept.to_vec_range(0, t)?);
    (0..t)
        .map(|j| {
            let n = usize::try_from(nk[j]).ok().filter(|&n| n <= kb).ok_or_else(|| bad(format!("kept count {}", nk[j])))?;
            let mut v: Vec<u32> = kept[j * kb..j * kb + n].iter().map(|&b| b as u32).collect();
            v.sort_unstable();
            Ok(v)
        })
        .collect()
}

/// `y = W x` for `nt` rows (f32 activations, f32 accumulation).
/// The first index of the largest logit (a NaN never wins; nothing above -inf gives 0), as the CLI's `argmax`.
pub(super) fn first_max(l: &[f32]) -> u32 {
    l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

pub(super) fn mm(ops: &Ops, st: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, y: &mut impl astral_gpu::DevMut<f32>, nt: usize, zero_ids: &DeviceBuffer<i32>) -> Result<()> {
    // Q4-14d (P1, opt-in): a prefill launch of a BF16 matrix on tensor cores.
    if nt > 8 && ops.gemv.p1_prefill().0 && Gemv::tf32_fits(m, m.k) {
        return ops.gemv.launch_tf32(st, m, x, m.k, y, nt as u32);
    }
    // L4 (ASTRAL_Q4_DENSE_TC_MIN=m, B class, default 8: off): a verify of more than m (at most 8) tokens runs its six-bit dense
    // matrices (ASTRAL_Q4_DENSE_Q6) on tensor cores (astral_gemv_q6_mma, f16 activations), so its rows no longer carry plain
    // decode's bits.
    if nt > 1 && nt <= 8 && nt > dense_tc_min() && m.q6 && m.k.is_multiple_of(32) {
        return ops.gemv.launch_q6_mma(st, m, x, m.k, y, nt as u32);
    }
    // L4 (ASTRAL_Q4_BF16_TC_MIN=m, B class, default 8: off): a verify of more than m (at most 8) tokens runs its bf16 matrices of
    // at least 4096 columns (the HC dz projections) on tensor cores (astral_gemv_bf16_mma, f16 activations).
    if nt > 1 && nt <= 8 && nt > bf16_tc_min() && m.k >= 4096 && Gemv::bf16_mma_fits(m, x, m.k) {
        return ops.gemv.launch_bf16_mma(st, m, x, m.k, y, nt as u32);
    }
    ops.gemv.launch_ids(st, m, x, m.k, y, &zero_ids.view(0, nt)?)
}

/// L4: `ASTRAL_Q4_BF16_TC_MIN` (default 8, read once).
fn bf16_tc_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| astral_core::settings::var("ASTRAL_Q4_BF16_TC_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// L4: `ASTRAL_Q4_DENSE_TC_MIN` (default 8, read once).
fn dense_tc_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| astral_core::settings::var("ASTRAL_Q4_DENSE_TC_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// A short launch may fork the attention prep and read-ahead lanes. Keep those launches,
/// every graph (nl == t), and every consumer of the last layer on the original path.
fn prefill_state_visit(plan: &ExecutionPlan, t: usize, nl: usize, ordinary_prefill: bool, observed: bool) -> Option<usize> {
    if !ordinary_prefill || observed || nl != 0 || t <= 8 {
        return None;
    }
    let last = plan.visits.last()?;
    (last.kind == LayerKind::Qsa && last.tap.is_none()).then_some(last.visit as usize)
}

/// One gated-residual step: normalise the streams, mix them into `s.inp`, copy any tap, run
/// `sub`, and inject its output from `s.o`. A state-only QSA produces no output to inject.
#[allow(clippy::too_many_arguments)]
fn hc_step(
    ops: &Ops,
    st: &Stream,
    sp: &Qwen4Spec,
    hc: &Hc,
    s: &mut Scratch,
    nt: u32,
    tap: TapDst<'_>,
    next: Option<&Hc>,
    qsa_state_only: bool,
    sub: impl FnOnce(&mut Scratch) -> Result<()>,
) -> Result<()> {
    let (h, stn) = (sp.hidden, sp.hc.streams);
    let shw = (h * stn) as usize;
    // Q4-21: the previous step's inject already left this step's normalised streams in `n`.
    let ready = std::mem::take(&mut s.n_ready);
    // Q4-21: the previous inject left x and its rows' 1 / rms (hinv), and n holds nothing.
    let lazy = std::mem::take(&mut s.n_lazy) && ready;
    let want = std::mem::take(&mut s.mixq_want);
    (s.mixq_fill, s.mixq_qx) = (None, false);
    // L4 (ASTRAL_Q4_PF_F16S=1): the launch's 16-bit streams, where it keeps them.
    let xbf = s.xbf;
    if !ready {
        match s.xb.as_ref().filter(|_| xbf) {
            Some(xb) => ops.q4.rms_groups(st, xb, shw, &hc.norm, &mut s.n, shw, h, stn, sp.rms_eps as f32, nt)?,
            None => ops.q4.rms_groups(st, &s.x, shw, &hc.norm, &mut s.n, shw, h, stn, sp.rms_eps as f32, nt)?,
        }
    }
    if lazy {
        match s.xb.as_ref().filter(|_| xbf) {
            Some(xb) => ops.gemv.launch_bf16_norm(st, &hc.dz, xb, &s.hinv, &hc.norm, &mut s.dz, nt)?,
            None => ops.gemv.launch_bf16_norm(st, &hc.dz, &s.x, &s.hinv, &hc.norm, &mut s.dz, nt)?,
        }
    } else {
        mm(ops, st, &hc.dz, &s.n, &mut s.dz, nt as usize, &s.zero_ids)?;
    }
    if nt > 16 {
        // Q4-21 (P1): the dot products of the mix on tensor cores.
        let r = sp.hc.lowrank;
        ops.q4.hc_prep(st, &s.dz, hc.dz.n as usize, &mut s.hca, Some(&mut s.inj), r, stn, nt)?;
        if stn == 4 {
            // Q4-21: quantise inp in the same kernel where layer_forward asked for it.
            match want {
                Some(MixQ::Ws) => {
                    let (up, hca, x, xb, hinv, nw, n, inp) = (&hc.up, &s.hca, &s.x, s.xb.as_ref().filter(|_| xbf), &s.hinv, &hc.norm, &s.n, &mut s.inp);
                    s.mixq_fill = Some(ops.gemv.s8_fill(h, nt, |q| match (lazy, xb) {
                        (true, Some(xb)) => ops.gemv.hc_mix_mma_norm_into(st, up, hca, xb, hinv, nw, inp, r, nt, q),
                        (true, None) => ops.gemv.hc_mix_mma_norm_into(st, up, hca, x, hinv, nw, inp, r, nt, q),
                        (false, _) => ops.gemv.hc_mix_mma_into(st, up, hca, n, inp, h, r, nt, q),
                    })?);
                }
                Some(MixQ::Qx) => {
                    let q = s.p1.as_mut().ok_or_else(|| bad("P1 MoE buffers missing".into()))?;
                    match (lazy, s.xb.as_ref().filter(|_| xbf)) {
                        (true, Some(xb)) => ops.gemv.hc_mix_mma_norm_into(st, &hc.up, &s.hca, xb, &s.hinv, &hc.norm, &mut s.inp, r, nt, &mut q.qx)?,
                        (true, None) => ops.gemv.hc_mix_mma_norm_into(st, &hc.up, &s.hca, &s.x, &s.hinv, &hc.norm, &mut s.inp, r, nt, &mut q.qx)?,
                        (false, _) => ops.gemv.hc_mix_mma_into(st, &hc.up, &s.hca, &s.n, &mut s.inp, h, r, nt, &mut q.qx)?,
                    }
                    s.mixq_qx = true;
                }
                None if lazy => match s.xb.as_ref().filter(|_| xbf) {
                    Some(xb) => ops.gemv.hc_mix_mma_norm(st, &hc.up, &s.hca, xb, &s.hinv, &hc.norm, &mut s.inp, r, nt)?,
                    None => ops.gemv.hc_mix_mma_norm(st, &hc.up, &s.hca, &s.x, &s.hinv, &hc.norm, &mut s.inp, r, nt)?,
                },
                None => ops.gemv.hc_mix_mma(st, &hc.up, &s.hca, &s.n, &mut s.inp, h, r, nt)?,
            }
        } else {
            ops.gemv.launch_tf32_bf16(st, &hc.up, stn * h, r, &s.hca, r, &mut s.hcd, nt)?;
            ops.q4.hc_comb(st, &s.n, &s.hcd, &mut s.inp, stn, h, nt)?;
        }
    } else {
        ops.q4.hc_mix(st, &s.n, &s.dz, hc.dz.n as usize, &hc.up, sp.hc.lowrank, &mut s.inp, Some(&mut s.inj), stn, h, nt)?;
    }
    match tap {
        TapDst::None => {}
        TapDst::Host(a) => {
            st.synchronize()?;
            a.extend(s.inp.to_vec_range(0, nt as usize * h as usize)?);
        }
        TapDst::Device { buf, col, stride } => {
            let len = buf.len() - col;
            ops.q4.copy_cols(st, &s.inp, h as usize, &mut buf.view_mut(col, len)?, stride, h, nt)?;
        }
    }
    debug_assert!(hc.inject);
    if lazy && !(nt > 16 && stn == 4) {
        return Err(bad("qwen4 hc_step: lazy normalised streams without the fused mix".to_string()));
    }
    sub(s)?;
    if qsa_state_only {
        return Ok(());
    }
    // Q4-21: only where the next step takes the fused mix and the f16 BF16 GEMM for its dz.
    let lazy_ok = next
        .is_some_and(|nx| nt > 16 && stn == 4 && h == 2048 && ops.gemv.p1_prefill().0 && ops.gemv.bf16_f16() && nx.dz.ty == GemvType::Bf16 && nx.dz.k == stn * h && Gemv::tf32_fits(&nx.dz, nx.dz.k));
    // Q4-21: the MoE's deferred combine, fused into the lazy inject or run here into `o`.
    if let Some((k, off, sgw)) = s.comb_defer.take() {
        let sg = s.sgu.view(off, s.sgu.len() - off)?;
        let eps = sp.rms_eps as f32;
        let fused = lazy_ok
            && match s.xb.as_mut().filter(|_| xbf) {
                Some(xb) => ops.q4.moe_combine_inject_inv(st, xb, &s.y, &s.rw, k, &s.sy, &sg, sgw, &s.inj, &mut s.hinv, stn, h, eps, nt)?,
                None => ops.q4.moe_combine_inject_inv(st, &mut s.x, &s.y, &s.rw, k, &s.sy, &sg, sgw, &s.inj, &mut s.hinv, stn, h, eps, nt)?,
            };
        if fused {
            (s.n_ready, s.n_lazy) = (true, true);
            return Ok(());
        }
        if s.comb_rms
            && nt <= 8
            && let Some(nx) = next
            && ops.q4.moe_combine_inject_rms(st, &mut s.x, &s.y, &s.rw, k, &s.sy, &sg, sgw, &s.inj, &nx.norm, &mut s.n, stn, h, eps, nt)?
        {
            (s.n_ready, s.n_lazy) = (true, false);
            return Ok(());
        }
        ops.q4.moe_combine(st, &s.y, &s.rw, k, &s.sy, &sg, sgw, &mut s.o, h, nt)?;
    }
    if let Some(nx) = next {
        let eps = sp.rms_eps as f32;
        let done = lazy_ok
            && match s.xb.as_mut().filter(|_| xbf) {
                Some(xb) => ops.q4.hc_inject_inv(st, xb, &s.o, &s.inj, &mut s.hinv, stn, h, eps, nt)?,
                None => ops.q4.hc_inject_inv(st, &mut s.x, &s.o, &s.inj, &mut s.hinv, stn, h, eps, nt)?,
            };
        if done {
            (s.n_ready, s.n_lazy) = (true, true);
            return Ok(());
        }
        if xbf {
            return Err(bad("qwen4 hc_step: 16-bit streams (ASTRAL_Q4_PF_F16S) off the lazy inject".to_string()));
        }
        if ops.q4.hc_inject_rms(st, &mut s.x, &s.o, &s.inj, &nx.norm, &mut s.n, stn, h, sp.rms_eps as f32, nt)? {
            (s.n_ready, s.n_lazy) = (true, false);
            return Ok(());
        }
    }
    match s.xb.as_mut().filter(|_| xbf) {
        Some(xb) => ops.q4.hc_inject(st, xb, &s.o, &s.inj, stn, h, nt),
        None => ops.q4.hc_inject(st, &mut s.x, &s.o, &s.inj, stn, h, nt),
    }
}

/// `attn_in`: where the attention input goes (see [`hc_step`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn layer_forward(
    ops: &Ops,
    st: &Stream,
    sp: &Qwen4Spec,
    l: &Layer,
    mix: &mut MixState,
    ple: Option<&mut DeviceBuffer<f32>>,
    s: &mut Scratch,
    capacity: u32,
    nt: u32,
    attn_in: TapDst<'_>,
    next_attn: Option<&Hc>,
    gdn_rec: Option<(&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>)>,
    ple_rec: Option<&mut DeviceBuffer<f32>>,
    mut lz: Option<LazyVisit<'_>>,
    qsa_state_only: bool,
) -> Result<()> {
    let (h, stn) = (sp.hidden, sp.hc.streams);
    let (shw, t) = ((h * stn) as usize, nt as usize);
    let eps = sp.rms_eps as f32;
    if let Some(cst) = ple {
        let p = l.ple.as_ref().ok_or_else(|| bad("a PLE visit on a layer without PLE weights".into()))?;
        let e = sp.ple.embed_dim as usize;
        ops.q4.fp8_rows(st, &s.ple_rows, &mut s.em, p.scale, t * e)?;
        // Q4-21: the key and the gated rows live in `n` and `y`, which hold nothing between layers (hc_step rewrites `n`
        // before reading it, the MoE `y`), so the PLE keeps no buffers of its own besides `value` and `line`.
        mm(ops, st, &p.key, &s.em, &mut s.n, t, &s.zero_ids)?;
        mm(ops, st, &p.value, &s.em, &mut s.value, t, &s.zero_ids)?;
        let xbf = s.xbf;
        // L4: the gate writes the conv input straight into the record.
        let mut kept = None;
        let line: &mut DeviceBuffer<f32> = match (lz.as_mut().and_then(|z| z.ple.take()), ple_rec) {
            (Some((cur, prev)), _) => {
                kept = Some(prev);
                cur
            }
            (None, Some(r)) => r,
            (None, None) => &mut s.line,
        };
        match s.xb.as_ref().filter(|_| xbf) {
            Some(xb) => ops.q4.ple_gate(st, &s.n, xb, &s.value, &p.nk, &p.nq, &p.nc, &mut s.y, &mut *line, stn, h, eps, nt)?,
            None => ops.q4.ple_gate(st, &s.n, &s.x, &s.value, &p.nk, &p.nq, &p.nc, &mut s.y, &mut *line, stn, h, eps, nt)?,
        }
        match (lz.as_ref(), kept) {
            (Some(z), Some(prev)) => z.k.ple_conv(st, &mut s.y, &*line, prev, z.tab, StateOff::of(cst, z.base)?, &p.conv, stn * h, sp.ple.conv_kernel, sp.ple.dilation, nt, z.segs)?,
            _ => ops.q4.ple_conv(st, &mut s.y, &*line, cst, &p.conv, stn * h, sp.ple.conv_kernel, sp.ple.dilation, nt)?,
        }
        match s.xb.as_mut().filter(|_| xbf) {
            Some(xb) => ops.q4.add(st, xb, &s.y, t * shw)?,
            None => ops.q4.add(st, &mut s.x, &s.y, t * shw)?,
        }
    }
    // Q4-21: the attention step's mix quantises for the mixer's input projection where mm takes the per-32
    // int8 GEMM (and the step takes the fused mix: hc_step quantises only there).
    let fused_mix = nt > 16 && stn == 4 && ops.gemv.p1_prefill().0;
    let first = match &l.mixer {
        Mixer::Gdn { wqkvz, .. } => wqkvz,
        Mixer::Qsa { wqkvi, .. } => wqkvi,
    };
    s.mixq_want = (fused_mix && first.k == h && ops.gemv.s8_per32(first, nt)).then_some(MixQ::Ws);
    hc_step(ops, st, sp, &l.attn_hc, s, nt, attn_in, Some(&l.mlp_hc), qsa_state_only, |s| match (&l.mixer, mix) {
        (Mixer::Gdn { wqkvz, wab, conv, neg_a, dt_bias, norm, out }, MixState::Gdn { conv: cst, ssm }) => {
            let g = &sp.gdn;
            let shape = GdnShape { k_heads: g.key_heads, v_heads: g.value_heads, head_dim: g.key_dim };
            let qkvw = shape.qkv_width() as usize;
            let (vh, zw) = (g.value_heads as usize, (g.value_heads * g.value_dim) as usize);
            let row = qkvw + zw;
            // L4: in a state-only verify the projections write the record, and the step reads it there (KV-3: a
            // lazy one's too, and its prepared rows).
            let mut prepared = None;
            let (qkvz, abuf): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>) = match (lz.as_mut().and_then(|z| z.gdn.take()), gdn_rec) {
                (Some((LazyGdn { qkvz, ab, qkv, beta, g }, prev)), _) => {
                    prepared = Some((qkv, beta, g, prev));
                    (qkvz, ab)
                }
                (None, Some((q, ab))) => (q, ab),
                (None, None) => (&mut s.qkvz, &mut s.ab),
            };
            // L1 (ASTRAL_Q4_PAR=1): wab on the second lane beside wqkvz.
            let par = s.par.as_ref().filter(|_| t <= 8);
            if let Some(p) = par {
                p.fork(st)?;
                mm(ops, &p.lane, wab, &s.inp, &mut *abuf, t, &s.zero_ids)?;
            }
            match s.mixq_fill.take() {
                Some(f) => ops.gemv.launch_s8_filled(st, wqkvz, nt, &mut *qkvz, f)?,
                None => mm(ops, st, wqkvz, &s.inp, &mut *qkvz, t, &s.zero_ids)?,
            }
            match par {
                Some(p) => p.join(st)?,
                None => mm(ops, st, wab, &s.inp, &mut *abuf, t, &s.zero_ids)?,
            }
            match (lz.as_ref(), prepared) {
                (Some(z), Some((qkv, beta, gg, prev))) => {
                    let tail = StateOff::of(cst, z.base)?;
                    z.k.gdn_conv_prep(st, shape, &*qkvz, &prev.qkvz, row, &GdnPrep { conv, ab: &*abuf, neg_a, dt_bias }, (&mut *qkv, &mut *beta, &mut *gg), z.tab, tail, nt)?;
                    let new = GdnRows { qkv: &*qkv, beta: &*beta, g: &*gg };
                    z.k.gdn_recur(st, &new, &prev.rows(), qkvw, z.tab, StateOff::of(ssm, z.base)?, &mut s.core, g.key_heads, g.value_heads, nt, z.segs, Some((&prev.qkvz, row, tail)))?;
                }
                _ => {
                    let (a, b) = (abuf.view(0, abuf.len())?, abuf.view(vh, abuf.len() - vh)?);
                    ops.qw.conv_silu(st, &*qkvz, row, &mut s.qkvc, nt, cst, conv, qkvw as u32)?;
                    ops.qw.gdn(st, shape, &mut s.qkvc, &b, &a, 2 * vh, neg_a, dt_bias, &mut s.beta, &mut s.g, ssm, &mut s.core, nt)?;
                }
            }
            let z = qkvz.view(qkvw, qkvz.len() - qkvw)?;
            let gate = match g.output_gate {
                GateKind::Sigmoid => NormGate::Sigmoid,
                GateKind::Silu => NormGate::Silu,
            };
            if nt > 8 && ops.gemv.p1_prefill().0 && ops.gemv.s8_per32(out, nt) {
                let core = &s.core;
                return ops.gemv.launch_s8_with(st, out, nt, &mut s.o, |qa| ops.q4.gated_norm_q8(st, core, &z, row, norm, qa, g.value_heads, g.value_dim, eps, gate, nt));
            }
            ops.q4.gated_norm(st, &s.core, &z, row, norm, &mut s.gn, g.value_heads, g.value_dim, eps, gate, nt)?;
            mm(ops, st, out, &s.gn, &mut s.o, t, &s.zero_ids)
        }
        (Mixer::Qsa { wqkvi, wo, q_norm, k_norm, iq_norm, ik_norm }, MixState::Qsa { kv, raw, bkeys }) => {
            let q = &sp.qsa;
            let (heads, kvh, hd) = (q.heads, q.kv_heads, q.head_dim);
            let row = wqkvi.n as usize;
            let off_qk = ((2 * heads + 2 * kvh) * hd) as usize;
            let theta = q.rope_theta as f32;
            let kb = q.block_topk();
            match s.mixq_fill.take() {
                Some(f) => ops.gemv.launch_s8_filled(st, wqkvi, nt, &mut s.qkvi, f)?,
                None => mm(ops, st, wqkvi, &s.inp, &mut s.qkvi, t, &s.zero_ids)?,
            }
            // L1 (ASTRAL_Q4_PAR=1): the attention prep (queries, gate, K / V store) on the second lane beside the indexer.
            let par = s.par.as_ref().filter(|_| t <= 8);
            let pst = match par {
                Some(p) => {
                    p.fork(st)?;
                    &p.lane
                }
                None => st,
            };
            if let Some(z) = lz.as_ref() {
                let QsaKv::Fp8 { kc, vc, ks, vs } = kv else { return Err(bad("a lazy verify without FP8 K / V".into())) };
                let off = Kv8 { kc: StateOff::of(kc, z.base)?, vc: StateOff::of(vc, z.base)?, ks: StateOff::of(ks, z.base)?, vs: StateOff::of(vs, z.base)? };
                let (a, x, keys) = (AttnShape { heads, kv_heads: kvh, rotary: q.rotary_dim, theta, eps, capacity }, idx_shape(sp, capacity), StateOff::of(bkeys, z.base)?);
                z.k.attn_prep8(pst, &s.qkvi, row, q_norm, k_norm, &mut s.q, &mut s.gate, off, z.tab, a, nt)?;
                z.k.idx_prep(st, &s.qkvi, row, off_qk, iq_norm, ik_norm, &mut s.qi, StateOff::of(raw, z.base)?, keys, z.tab, x, nt, z.segs)?;
                z.k.idx_select(st, &s.qi, keys, &mut s.scores, &mut s.kept, &mut s.nkept, z.tab, x, kb, nt, z.segs)?;
                if let Some(p) = par {
                    p.join(st)?;
                }
                z.k.attn_sparse8(st, &s.q, off, &mut s.work, &mut s.attn, &s.kept, &s.nkept, kb, z.tab, a, q.compress, nt, Some((&s.gate, z.attn_parts)))?;
                return mm(ops, st, wo, &s.attn, &mut s.o, t, &s.zero_ids);
            }
            match kv {
                QsaKv::F16 { kc, vc } => ops.qw.attn_prep(pst, &s.qkvi, row, q_norm, k_norm, &mut s.q, &mut s.gate, kc, vc, &s.pos, heads, kvh, q.rotary_dim, theta, eps, capacity, nt)?,
                QsaKv::Fp8 { kc, vc, ks, vs } => {
                    ops.q4.attn_prep8(pst, &s.qkvi, row, q_norm, k_norm, &mut s.q, &mut s.gate, kc, vc, ks, vs, &s.pos, heads, kvh, q.rotary_dim, theta, eps, capacity, nt)?
                }
            }
            ops.q4.idx_prep(st, &s.qkvi, row, off_qk, iq_norm, ik_norm, &mut s.qi, raw, bkeys, &s.pos, q.index_heads, q.index_head_dim, q.compress, q.rotary_dim, theta, eps, capacity, nt)?;
            // The cache (including FP8 scales), raw indexer ring and completed block keys are
            // persistent. Selection and the reader only produce this launch's attention output.
            if !qsa_state_only {
                ops.q4.idx_select(st, &s.qi, &*bkeys, &mut s.scores, &mut s.kept, &mut s.nkept, &s.pos, q.index_heads, q.index_head_dim, q.compress, kb, capacity / q.compress, nt)?;
            }
            if let Some(p) = par {
                p.join(st)?;
            }
            if qsa_state_only {
                return Ok(());
            }
            // M4-A2: the reader in launches of at most SPARSE_ROWS rows, so its split workspace is sized for SPARSE_ROWS
            // rows. A row's work reads only its own query, kept blocks, count and position (pos + row), so the outputs
            // are bit for bit those of one launch over all rows.
            let (hq, kbu) = ((heads * hd) as usize, kb as usize);
            for (j, r0) in (0..t).step_by(SPARSE_ROWS).enumerate() {
                let n = (t - r0).min(SPARSE_ROWS);
                let (qv, kept, nkept, pos) = (s.q.view(r0 * hq, n * hq)?, s.kept.view(r0 * kbu, n * kbu)?, s.nkept.view(r0, n)?, s.pos.view(j, 1)?);
                let mut out = s.attn.view_mut(r0 * hq, n * hq)?;
                match kv {
                    QsaKv::F16 { kc, vc } => ops.q4.attn_sparse(st, &qv, &*kc, &*vc, &mut s.work, &mut out, &kept, &nkept, kb, &pos, heads, kvh, q.compress, capacity, n as u32)?,
                    QsaKv::Fp8 { kc, vc, ks, vs } => {
                        ops.q4.attn_sparse8(st, &qv, &*kc, &*vc, &*ks, &*vs, &mut s.work, &mut out, &kept, &nkept, kb, &pos, heads, kvh, q.compress, capacity, n as u32)?
                    }
                }
            }
            if nt > 8 && ops.gemv.p1_prefill().0 && ops.gemv.s8_per32(wo, nt) {
                let (attn, gate) = (&s.attn, &s.gate);
                return ops.gemv.launch_s8_with(st, wo, nt, &mut s.o, |qa| ops.q4.mul_sigmoid_q8(st, attn, gate, qa, heads * hd, nt));
            }
            ops.q4.mul_sigmoid(st, &mut s.attn, &s.gate, t * (heads * hd) as usize)?;
            mm(ops, st, wo, &s.attn, &mut s.o, t, &s.zero_ids)
        }
        _ => Err(bad("layer and state kinds differ".into())),
    })?;
    if qsa_state_only {
        return Ok(());
    }
    // Q4-21: the MLP step's mix quantises into the P1 MoE's qx where the MoE would quantize(inp) (MOE_NOREP).
    let moe_p1 = nt > 8 && ops.gemv.p1_prefill().1 && (ops.gemv.iq_mma() || (l.moe.gate_up.ty == GemvType::Nvfp4 && l.moe.down.ty == GemvType::Nvfp4));
    if moe_p1 && let Some(q) = &s.p1 {
        q.check_consumers(&ops.gemv, &l.moe, s.route_visit)?;
    }
    s.mixq_want = (fused_mix && moe_p1 && s.p1.as_ref().is_some_and(|q| q.norep && q.qx.k == h)).then_some(MixQ::Qx);
    hc_step(ops, st, sp, &l.mlp_hc, s, nt, TapDst::None, next_attn, false, |s| {
        let m = &sp.moe;
        let (k, ex, inter, si) = (m.top_k, m.experts, m.inter, m.shared_inter);
        let tk = t * k as usize;
        let sgw = (2 * si + 1) as usize;
        // L1 (ASTRAL_Q4_PAR=1): the shared expert on the second lane beside the router and the routed experts (at most 8 tokens:
        // no P1, no sort, no QX_SHARE and no deferred combine).
        if let Some(p) = s.par.as_ref().filter(|_| t <= 8) {
            p.fork(st)?;
            mm(ops, &p.lane, &l.moe.shared_gu, &s.inp, &mut s.sgu, t, &s.zero_ids)?;
            ops.q4.swiglu(&p.lane, &s.sgu, sgw, si, &mut s.sact, nt)?;
            mm(ops, &p.lane, &l.moe.shared_down, &s.sact, &mut s.sy, t, &s.zero_ids)?;
        }
        // The router stays on the GEMV (P0) under P1, so P1 moves the routing only through its input; Q4-21
        // moves a prefill's router onto the tensor cores too.
        // L1 (v3.0.425, ASTRAL_Q4_ROUTER_FUSE=1): at most 8 tokens, the router GEMV, its top-k and (IQ_DQ gate_up) quantize(inp) in
        // one launch, the same bits as the separate kernels below.
        let fuse_router = t <= 8 && s.router_cnt.is_some() && l.moe.router.n == ex && ops.gemv.bf16_warp_rows(&l.moe.router, nt);
        let mut router_qx = false;
        if fuse_router {
            let qx = match s.iq_dq.as_mut() {
                Some((qx, _)) if ops.gemv.iq_dq(&l.moe.gate_up) => Some(qx),
                _ => None,
            };
            router_qx = qx.is_some();
            let cnt = s.router_cnt.as_mut().ok_or_else(|| bad("router counter missing".into()))?;
            ops.q4.router_fused(st, &l.moe.router, &s.inp, &mut s.rl, k, m.norm_topk_prob, &mut s.ids, &mut s.rw, nt, cnt, qx)?;
        } else {
            if t > 16 {
                mm(ops, st, &l.moe.router, &s.inp, &mut s.rl, t, &s.zero_ids)?;
            } else {
                ops.gemv.launch_ids(st, &l.moe.router, &s.inp, l.moe.router.k, &mut s.rl, &s.zero_ids.view(0, t)?)?;
            }
            ops.q4.router(st, &s.rl, ex, k, m.norm_topk_prob, &mut s.ids, &mut s.rw, nt)?;
        }
        // L0 (ASTRAL_Q4_ROUTE_LOG=1): the routed ids of a launch of at most lmax rows into this visit's slot.
        if t <= s.lmax && s.route_visit < ROUTE_LOG_VISITS {
            let off = s.route_visit * s.lmax * k as usize;
            if let Some(f) = s.route_force.as_ref() {
                s.ids.copy_range_from_async(0, f, off, tk, st)?;
            }
            if let Some(rl) = s.route_log.as_mut() {
                rl.copy_range_from_async(off, &s.ids, 0, tk, st)?;
            }
        }
        let ids = s.ids.view(0, tk)?;
        // Q4-14b / Q4-14c: a launch of more than one token shares each routed expert's weight loads between its slots,
        // up to 8 tokens through the in-kernel grouping and longer launches (prefill) through a sort by expert.
        // Q4-14d (P1, opt-in): the sorted slots of a prefill run on tensor cores with f16 activations instead.
        // Q4-17Q H2a / H2b: IQ experts (GGUF blocks): grouped and sorted kernels keep the per-row GEMV's bits; under P1
        // a prefill takes their tensor-core kernel (step 2) unless ASTRAL_Q4_IQ_MMA=0.
        let p1 = moe_p1;
        let sorted = t > 8 && ops.gemv.moe_sort();
        let norep = p1 && s.p1.as_ref().is_some_and(|q| q.norep);
        // L1 (ASTRAL_Q4_IQ_DQ=1, B class): at most 8 tokens, IQ3_XXS / IQ3_S experts take int8 activations (dp4a): gate_up reads
        // quantize(inp) (slot s: token s / k, no rep_rows), down reads SwiGLU's int8 output; other types keep the exact path.
        let dq = s.iq_dq.is_some() && !p1 && !sorted && t <= 8;
        let (dq_g, dq_d) = (dq && ops.gemv.iq_dq(&l.moe.gate_up), dq && ops.gemv.iq_dq(&l.moe.down));
        if !norep && !dq_g {
            ops.q4.rep_rows(st, &s.inp, &mut s.xr, h, k, nt)?;
        }
        if p1 {
            let q = s.p1.as_mut().ok_or_else(|| bad("P1 MoE buffers missing".into()))?;
            ops.gemv.sort_slots(st, &ids, ex, &mut s.sort_order, &mut s.sort_start)?;
            // Each launch takes the work list in the item size its kernel expects (Q4-21: 128 slots for the IQ int8 kernels
            // under ASTRAL_Q4_IQ_T128); both lists come from the same sort, so idx is the same.
            let (tg, td) = (ops.gemv.iq_s8_tok(&l.moe.gate_up), ops.gemv.iq_s8_tok(&l.moe.down));
            let mut ni = 0;
            const MMA: u32 = astral_kernels::ops::MMA_TOKENS as u32;
            if tg == MMA || td == MMA {
                ni = ops.gemv.moe_mma_items(st, &s.sort_order, &s.sort_start, tk as u32, ex, &mut q.items, &mut q.idx)?;
            }
            if tg > MMA && td > MMA && tg != td {
                return Err(bad(format!("MoE work items of {tg} and {td} slots in one layer")));
            }
            let wide = if tg > MMA { tg } else { td };
            let mut ni128 = 0;
            if tg > MMA || td > MMA {
                ni128 = ops.gemv.moe_mma_items_tok(st, &s.sort_order, &s.sort_start, tk as u32, ex, &mut q.items128, &mut q.idx, wide)?;
            }
            let (ig, ng) = if tg > MMA { (&q.items128, ni128) } else { (&q.items, ni) };
            let (id, nd) = if td > MMA { (&q.items128, ni128) } else { (&q.items, ni) };
            let xrows = if norep {
                ops.q4.div_u32(st, &q.idx, &mut q.xtok, k, tk as u32)?;
                // Q4-21: hc_step's mix already wrote quantize(inp) into qx.
                if !std::mem::take(&mut s.mixq_qx) {
                    ops.gemv.quantize(st, &s.inp, h, t as u32, &mut q.qx)?;
                }
                t as u32
            } else {
                ops.gemv.quantize(st, &s.xr, h, tk as u32, &mut q.qx)?;
                tk as u32
            };
            let xi = if norep { &q.xtok } else { &q.idx };
            // Q4-21: SwiGLU and its quantisation in the gate_up kernel's epilogue (the same bits).
            let fused = ops.gemv.launch_mma_swq(st, &l.moe.gate_up, &q.qx, xrows, &mut q.qa, tk as u32, ig, ng, xi, &q.idx, tk as u32)?;
            if !fused {
                ops.gemv.launch_mma(st, &l.moe.gate_up, &q.qx, xrows, &mut s.gu, tk as u32, ig, ng, xi, &q.idx, tk as u32)?;
                ops.qw.swiglu_q8(st, &s.gu, 2 * inter as usize, &mut q.qa, tk as u32)?;
            }
            ops.gemv.launch_mma(st, &l.moe.down, &q.qa, tk as u32, &mut s.y, tk as u32, id, nd, &q.idx, &q.idx, tk as u32)?;
        } else {
            if sorted {
                ops.gemv.sort_slots(st, &ids, ex, &mut s.sort_order, &mut s.sort_start)?;
                ops.gemv.launch_sorted(st, &l.moe.gate_up, &s.xr, h, &mut s.gu, &s.sort_order, &s.sort_start, tk as u32)?;
            } else if dq_g {
                let (qx, _) = s.iq_dq.as_mut().ok_or_else(|| bad("IQ_DQ buffers missing".into()))?;
                if !router_qx {
                    ops.gemv.quantize(st, &s.inp, h, t as u32, qx)?;
                }
                ops.gemv.launch_ids_dq(st, &l.moe.gate_up, qx, k, &mut s.gu, &ids)?;
            } else if t > 1 {
                ops.gemv.launch_ids_grouped(st, &l.moe.gate_up, &s.xr, h, &mut s.gu, &ids)?;
            } else {
                ops.gemv.launch_ids(st, &l.moe.gate_up, &s.xr, h, &mut s.gu, &ids)?;
            }
            if dq_d {
                let (_, qa) = s.iq_dq.as_mut().ok_or_else(|| bad("IQ_DQ buffers missing".into()))?;
                ops.qw.swiglu_q8(st, &s.gu, 2 * inter as usize, qa, tk as u32)?;
            } else {
                ops.q4.swiglu(st, &s.gu, 2 * inter as usize, inter, &mut s.act, tk as u32)?;
            }
            if sorted {
                ops.gemv.launch_sorted(st, &l.moe.down, &s.act, inter, &mut s.y, &s.sort_order, &s.sort_start, tk as u32)?;
            } else if dq_d {
                let (_, qa) = s.iq_dq.as_ref().ok_or_else(|| bad("IQ_DQ buffers missing".into()))?;
                ops.gemv.launch_ids_dq(st, &l.moe.down, qa, 1, &mut s.y, &ids)?;
            } else if t > 1 {
                ops.gemv.launch_ids_grouped(st, &l.moe.down, &s.act, inter, &mut s.y, &ids)?;
            } else {
                ops.gemv.launch_ids(st, &l.moe.down, &s.act, inter, &mut s.y, &ids)?;
            }
        }
        // Q4-21: where mm would take the per-32 int8 GEMM (it quantises inp with Gemv::quantize first), the
        // routed experts' activations already hold those int8 rows and scales (norep: quantize(inp), t rows): the same bits.
        let qx_share = norep && nt > 8 && ops.gemv.p1_prefill().0 && ops.gemv.s8_per32(&l.moe.shared_gu, nt);
        if let Some(p) = s.par.as_ref().filter(|_| t <= 8) {
            p.join(st)?;
        } else {
            if qx_share {
                let q = s.p1.as_ref().ok_or_else(|| bad("P1 MoE buffers missing".into()))?;
                ops.gemv.launch_q8_s8_l(st, &l.moe.shared_gu, &q.qx, nt, &mut s.sgu)?;
            } else {
                mm(ops, st, &l.moe.shared_gu, &s.inp, &mut s.sgu, t, &s.zero_ids)?;
            }
            ops.q4.swiglu(st, &s.sgu, sgw, si, &mut s.sact, nt)?;
            mm(ops, st, &l.moe.shared_down, &s.sact, &mut s.sy, t, &s.zero_ids)?;
        }
        // Q4-21 (more than 16 tokens; at most 8 with ASTRAL_Q4_COMB_RMS=1): hc_step combines (in its inject where that runs, else before
        // injecting).
        if nt > 16 || (s.comb_rms && nt <= 8) {
            s.comb_defer = Some((k, 2 * si as usize, sgw));
            return Ok(());
        }
        let sg = s.sgu.view(2 * si as usize, s.sgu.len() - 2 * si as usize)?;
        ops.q4.moe_combine(st, &s.y, &s.rw, k, &s.sy, &sg, sgw, &mut s.o, h, nt)
    })
}

impl Session {
    /// Copies the in-place state into the snapshot (allocated on first use), ordered on the stream
    /// before the step's kernels.
    pub(super) fn snapshot(&mut self) -> Result<()> {
        if self.snap.is_none() {
            let z = |b: &DeviceBuffer<f32>| DeviceBuffer::<f32>::zeroed(&self.ctx, b.len());
            let mut gdn = Vec::with_capacity(self.gdn.len());
            for m in &self.gdn {
                let MixState::Gdn { conv, ssm } = m else {
                    return Err(bad("a QSA state among the GDN slots".into()));
                };
                gdn.push((z(conv)?, z(ssm)?));
            }
            let ple_conv = self.ple_conv.iter().map(z).collect::<Result<Vec<_>>>()?;
            self.snap = Some(Snapshot { gdn, ple_conv, ple_history: Vec::new(), batch: None });
        }
        let Session { gdn, ple_conv, ple_history, stream, snap, ops, ctx, .. } = self;
        let snap = snap.as_mut().expect("allocated above");
        if let Some(key) = snap_pairs(gdn, ple_conv, snap) {
            if snap.batch.as_ref().is_none_or(|b| b.key != key) {
                let (sv, rs) = (snap_chunks(&key, true), snap_chunks(&key, false));
                let n = u32::try_from(sv.len() / 3).map_err(|_| bad("snapshot chunks".into()))?;
                snap.batch = Some(SnapBatch { key, save: DeviceBuffer::from_slice(ctx, &sv)?, restore: DeviceBuffer::from_slice(ctx, &rs)?, n });
            }
            let b = snap.batch.as_ref().expect("built above");
            ops.q4.copy_chunks(stream, &b.save, b.n)?;
            snap.ple_history.clone_from(ple_history);
            return Ok(());
        }
        snap.batch = None;
        for (m, (c2, s2)) in gdn.iter().zip(&mut snap.gdn) {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            c2.copy_from_device_async(conv, stream)?;
            s2.copy_from_device_async(ssm, stream)?;
        }
        for (c2, c) in snap.ple_conv.iter_mut().zip(ple_conv.iter()) {
            c2.copy_from_device_async(c, stream)?;
        }
        snap.ple_history.clone_from(ple_history);
        Ok(())
    }

    /// Back to the snapshot at boundary `start` (the session is poisoned if a copy fails).
    pub(super) fn restore(&mut self, start: u64) -> Result<()> {
        let Session { gdn, ple_conv, ple_history, stream, snap, fault, poisoned, pos, plan, ops, .. } = self;
        let snap = snap.as_ref().ok_or_else(|| bad("restore without a snapshot".into()))?;
        // LQ-R02's fault arm: the GDN slots of extra-pass visits, left as the step wrote them.
        let mut extra = vec![false; gdn.len()];
        if *fault == TxnFault::SkipExtraPassRestore {
            for (i, v) in plan.visits.iter().enumerate() {
                if v.kind == LayerKind::Gdn && plan.pass_of(i) > 0 {
                    extra[v.state_slot as usize] = true;
                }
            }
        }
        *poisoned = true;
        // L4: the chunk list the snapshot used, if the buffers are still those (no fault arm).
        let batch = snap.batch.as_ref().filter(|b| *fault == TxnFault::None && snap_pairs(gdn, ple_conv, snap).is_some_and(|k| k == b.key));
        if let Some(b) = batch {
            ops.q4.copy_chunks(stream, &b.restore, b.n)?;
        } else if *fault != TxnFault::SkipGdnRestore {
            for ((m, (c2, s2)), _) in gdn.iter_mut().zip(&snap.gdn).zip(&extra).filter(|(_, e)| !**e) {
                let MixState::Gdn { conv, ssm } = m else {
                    return Err(bad("a QSA state among the GDN slots".into()));
                };
                conv.copy_from_device_async(c2, stream)?;
                ssm.copy_from_device_async(s2, stream)?;
            }
        }
        if batch.is_none() && *fault != TxnFault::SkipPleRestore {
            for (c, c2) in ple_conv.iter_mut().zip(&snap.ple_conv) {
                c.copy_from_device_async(c2, stream)?;
            }
        }
        stream.synchronize()?;
        ple_history.clone_from(&snap.ple_history);
        *pos = u32::try_from(start).map_err(|_| bad(format!("boundary {start}")))?;
        *poisoned = false;
        Ok(())
    }

    /// Host-side inputs of one launch: embedding rows, PLE table rows (advancing the token history), position.
    /// M4-A1: only the launch's rows are built and copied (the kernels read `tokens.len()` rows), so a decode step
    /// no longer moves `tmax` rows. M4-E: PLE rows are read from parts located at load (no name built or looked up
    /// per row), a prefill launch's on up to `readers` threads; the bytes are the same whichever thread read them.
    pub(super) fn upload(&mut self, tokens: &[u32]) -> Result<()> {
        self.drop_cands();
        // Q4-21: a prefill launch may find its rows already built in the opposite pinned slot while
        // the previous launch ran; flip `active` and issue H2D DMA with zero host-to-host copy.
        let (el, pl, hist_out) = match self.ring.take_matching(tokens, &self.ple_history) {
            Some(st) => (st.emb_len, st.ple_len, st.hist_out),
            None => {
                let slot = self.ring.active();
                let tables = RowTables::new(&self.w, self.row_maps.as_ref());
                let (hist_out, el, pl) = prepare_into(&tables, &self.row_pool, tokens, &self.ple_history, self.pin.slots[slot].emb.as_mut_slice(), self.pin.slots[slot].ple.as_mut_slice())?;
                (el, pl, hist_out)
            }
        };
        let active = self.ring.active();
        self.s.emb.copy_prefix_from_pinned_async(&self.pin.slots[active].emb, el, &self.stream)?;
        if pl > 0 {
            self.s.ple_rows.copy_prefix_from_pinned_async(&self.pin.slots[active].ple, pl, &self.stream)?;
        }
        self.ple_history = hist_out;
        let rp = row_positions(self.pos, tokens.len());
        let rl = rp.len();
        self.pin.pos.as_mut_slice()[..rl].copy_from_slice(&rp);
        self.s.pos.copy_prefix_from_pinned_async(&self.pin.pos, rl, &self.stream)
    }

    /// `ASTRAL_Q4_ROW_MAP` (default on, `0` to disable): maps the embedding table's and the PLE table's files, so that
    /// prefill and decode rows are copied from the page cache without system calls; the tables' pages are mapped ahead
    /// (false when the kernel cannot: they are then faulted on first use).
    pub fn map_host_tables(&mut self) -> Result<bool> {
        let m = RowMaps::new(&self.w)?;
        let ok = std::iter::once(&m.emb).chain(&m.parts).all(|&(i, at, n)| m.maps[i].populate(at, n));
        self.row_maps = Some(m);
        Ok(ok)
    }

    /// Q4-21 (`ASTRAL_Q4_PLE_WARM=1`; P-E): reads the embedding table and the PLE table once with `threads` readers, so that the
    /// page cache holds them when requests come. [`Self::prepare`] reads their rows at every prefill; after a server load the
    /// page cache held only part of them, and a new text prefilled 3-8 % slower than a repeated one (probes, v3.0.369). Returns
    /// the bytes read.
    pub fn warm_host_tables(&self, threads: usize) -> Result<u64> {
        const PIECE: u64 = 64 << 20;
        let mut locs = vec![self.w.emb_loc.clone()];
        if let Some(p) = self.w.layers.iter().find_map(|l| l.ple.as_ref()) {
            locs.extend(p.parts.iter().cloned());
        }
        let pieces: Vec<(&TensorLoc, u64, u64)> = locs.iter().flat_map(|l| (0..l.tensor().len.div_ceil(PIECE)).map(move |i| (l, i * PIECE, (l.tensor().len - i * PIECE).min(PIECE)))).collect();
        let (set, threads) = (&*self.w.set, threads.clamp(1, 16));
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|k| {
                    let pieces = &pieces;
                    sc.spawn(move || -> Result<()> {
                        let mut buf = vec![0u8; PIECE as usize];
                        for &(l, at, n) in pieces.iter().skip(k).step_by(threads) {
                            set.read_located(l, at, &mut buf[..n as usize])?;
                        }
                        Ok(())
                    })
                })
                .collect();
            hs.into_iter().try_for_each(|h| h.join().map_err(|_| bad("warm reader thread panicked".into()))?)
        })?;
        Ok(pieces.iter().map(|p| p.2).sum())
    }

    /// Q4-24: bytes of the host tables [`Self::prepare`] reads rows of (embedding and PLE): they stay in the page cache, which
    /// the host tier for parked conversations leaves them.
    pub fn host_table_bytes(&self) -> u64 {
        self.host_table_ranges().iter().map(|r| r.2).sum()
    }

    /// Q4-24: where the host tables are: (file, offset, length) of the embedding tensor and of each PLE part.
    pub fn host_table_ranges(&self) -> Vec<(std::path::PathBuf, u64, u64)> {
        let set = &*self.w.set;
        let mut names = vec![format!("{PREFIX}embed_tokens.weight")];
        if let Some(p) = self.w.layers.iter().find_map(|l| l.ple.as_ref()) {
            names.extend(p.parts.iter().map(|l| l.tensor().name.clone()));
        }
        names.iter().filter_map(|n| Some((set.dir().join(set.shard_of(n)?), set.tensor(n)?.offset, set.tensor(n)?.len))).collect()
    }

    /// Runs `tokens` (at most `tmax`) at `pos`; logits for the last `nl` tokens; with `trace`, every
    /// layer's output (and with `teacher`, each layer's input replaced by `teacher(layer)`); with
    /// `dump`, the listed layers' inputs, outputs and kept blocks appended.
    pub(super) fn launch(&mut self, tokens: &[u32], nl: usize, trace: Option<&mut Trace>, teacher: Option<&dyn Fn(usize) -> Vec<f32>>, dump: Option<&mut [LayerDump]>) -> Result<()> {
        self.launch_queued(tokens, nl, trace, teacher, dump)?;
        self.finish_launch(tokens.len())
    }

    /// Enqueues a launch's uploads, kernels, and optional overlapped prefill preload on `self.stream` without synchronizing.
    /// Leaves `self.poisoned = true` until [`Self::finish_launch`] succeeds.
    pub(super) fn launch_queued(&mut self, tokens: &[u32], nl: usize, trace: Option<&mut Trace>, teacher: Option<&dyn Fn(usize) -> Vec<f32>>, dump: Option<&mut [LayerDump]>) -> Result<()> {
        let t = tokens.len();
        if t == 0 || t > self.s.tmax || nl > t || nl > self.s.lmax || self.pos as usize + t > self.capacity as usize {
            return Err(bad(format!("launch of {t} tokens at {} (tmax {}, lmax {}, capacity {})", self.pos, self.s.tmax, self.s.lmax, self.capacity)));
        }
        self.usable()?;
        self.settle()?;
        // KV-1: a kernel must not meet an unmapped row (the engine makes room before; this takes free blocks or refuses).
        if !self.reserve_rows(self.pos as usize + t)? {
            return Err(bad(format!("launch of {t} tokens at {}: the block pool has no room", self.pos)));
        }
        // Cleared only when the launch completes: a failure past this point leaves the state undefined.
        self.poisoned = true;
        self.taps_nth += 1;
        self.upload(tokens)?;
        // Q4-20: a launch with logits and nothing traced replays the graph captured for its shape (ASTRAL_Q4_GRAPH=1: one
        // token; 2: also every launch of at most lmax and GRAPH_MAX_TOKENS tokens, as verify steps are).
        let key = (t, nl, self.recording);
        let plain_trunk = trace.is_none() && teacher.is_none() && dump.is_none() && self.mtp.is_none() && self.lw.is_none();
        let graphable = self.graph.level > 0 && (t == 1 || (self.graph.level > 1 && t <= self.s.lmax.min(GRAPH_MAX_TOKENS))) && nl == t && plain_trunk;
        if graphable && !self.graph.execs.iter().any(|(k, _)| *k == key) {
            // Nothing runs during a capture: on failure the eager launch below does the work.
            self.capture(key)?;
        }
        match self.graph.execs.iter().find(|(k, _)| graphable && self.graph.level > 0 && *k == key) {
            Some((_, g)) => {
                g.launch(&self.stream)?;
                self.graph.replays += 1;
            }
            None => {
                // Tap presence isn't part of the graph key. Only an eager prefill may omit the
                // copies, never a capture, a graph fallback, a verify or a diagnostic launch.
                let skip_taps = self.dfeed.skip_taps(graphable, plain_trunk && self.draft.is_some() && !self.recording);
                self.launch_kernels(t, nl, trace, teacher, dump, skip_taps)?;
            }
        }
        // Q4-21: the next prefill launch's rows are built directly into the inactive pinned slot while
        // this launch runs on the GPU (a failure is left to its own upload to report).
        if let Some(next) = self.prefetch.take() {
            let back = self.ring.back();
            let tables = RowTables::new(&self.w, self.row_maps.as_ref());
            match prepare_into(&tables, &self.row_pool, &next, &self.ple_history, self.pin.slots[back].emb.as_mut_slice(), self.pin.slots[back].ple.as_mut_slice()) {
                Ok((hist_out, emb_len, ple_len)) => {
                    self.ring.stage(StagedPin { tokens: next, hist_in: self.ple_history.clone(), hist_out, emb_len, ple_len, slot: back });
                }
                Err(_) => self.ring.invalidate(),
            }
        }
        Ok(())
    }

    /// Synchronizes `self.stream` after [`Self::launch_queued`] (and any trailing stream-ordered readbacks), advances `self.pos`,
    /// and clears `self.poisoned`.
    pub(super) fn finish_launch(&mut self, t: usize) -> Result<()> {
        self.stream.synchronize()?;
        self.pos += t as u32;
        self.poisoned = false;
        Ok(())
    }

    /// Q4-20: captures the kernels of a launch of shape `key` (tokens, logits rows, state-only record) as a graph; nothing
    /// runs. A failed capture turns graphs off for this session.
    pub(super) fn capture(&mut self, key: (usize, usize, bool)) -> Result<()> {
        self.stream.begin_capture()?;
        let recording = std::mem::replace(&mut self.recording, key.2);
        let body = self.launch_kernels(key.0, key.1, None, None, None, false);
        let end = self.stream.end_capture();
        self.recording = recording;
        match body.and(end) {
            Ok(g) => self.graph.execs.push((key, g)),
            Err(e) => {
                eprintln!("qwen4: graph capture of {} tokens failed, launching eagerly from now on: {e}", key.0);
                self.graph.level = 0;
            }
        }
        Ok(())
    }

    /// Q4-20: captures up front every shape this session replays (one token; with `ASTRAL_Q4_GRAPH=2` and a DFlash2 draft
    /// also each verify of up to lmax tokens and the draft's proposal), so that no step pays for a capture. Nothing runs.
    /// Call it after attaching the draft: its taps are part of the graphs. Returns the number of graphs held.
    pub fn warm_graphs(&mut self) -> Result<usize> {
        // KV-3 (ASTRAL_Q4_LAZY_DRAFT=1, default off, with ASTRAL_Q4_LAZY and a block pool).
        if !self.dlazy && self.merges() && astral_core::settings::var_os("ASTRAL_Q4_LAZY_DRAFT").is_some_and(|v| v == "1") {
            let base = self.state_base();
            self.dlazy = self.draft.as_mut().map_or(Ok(false), |d| d.enable_rows(&self.ctx, &self.reg, base))?;
            eprintln!("qwen4 draft: context rows with the next proposal, one for several conversations: {}", self.dlazy);
        }
        if self.graph.level == 0 || self.mtp.is_some() || self.lw.is_some() {
            return Ok(0);
        }
        let spec = self.draft.is_some() && self.graph.level > 1;
        let lazy = spec && self.lazy_on();
        let state_only = spec && !lazy && self.commit_mode == CommitMode::StateOnly;
        if state_only {
            self.record_alloc()?;
        }
        let mut keys = vec![(1, 1, false)];
        if lazy {
            // Shared by every state: captured once.
            // KV-3: with a block pool also those of several conversations' rows.
            let many = if self.merges() { &[1, SEGS_MAX as u32][..] } else { &[1] };
            for key in (0..=self.s.lmax).flat_map(|t| many.iter().flat_map(move |&n| [(t, 0, n), (t, 1, n)])) {
                if self.graph.level > 1 && !self.lazy.as_ref().is_some_and(|z| z.execs.iter().any(|(k, _)| *k == key)) {
                    self.capture_lazy(key)?;
                }
            }
        } else if spec {
            keys.extend((1..=self.s.lmax.min(GRAPH_MAX_TOKENS)).map(|t| (t, t, state_only)));
        }
        for k in keys {
            if self.graph.level > 0 && !self.graph.execs.iter().any(|(e, _)| *e == k) {
                self.capture(k)?;
            }
        }
        if let Some(d) = self.draft.as_mut().filter(|_| spec) {
            match self.taps.as_ref().filter(|_| self.dlazy) {
                Some(tp) => d.warm_rows(&self.ops.gemv, &self.stream, &self.w.lm_head, &tp.cat)?,
                None => d.warm_graph(&self.ops.gemv, &self.stream, &self.w.lm_head)?,
            }
        }
        Ok(self.graph.execs.len() + self.lazy.as_ref().map_or(0, |z| z.execs.len()))
    }

    /// The kernels of [`Self::launch`] after its uploads, on `self.stream` (captured by Q4-20 for one-token launches).
    pub(super) fn launch_kernels(
        &mut self,
        t: usize,
        nl: usize,
        mut trace: Option<&mut Trace>,
        teacher: Option<&dyn Fn(usize) -> Vec<f32>>,
        mut dump: Option<&mut [LayerDump]>,
        skip_taps: bool,
    ) -> Result<()> {
        let base = self.state_base();
        // A session with graph replay or lazy verification enabled still prefills eagerly. Only
        // the current launch matters. The draft keeps all of its earlier attention-input taps.
        let state_visit = if self.pf_last_state {
            let ordinary = self.lw.is_none() && self.mtp.is_none() && !self.recording && self.lazy.as_ref().is_none_or(|z| z.run.is_none() && !z.open);
            let observed = trace.is_some() || teacher.is_some() || dump.is_some() || self.s.route_log.is_some() || self.s.route_force.is_some() || self.fault != TxnFault::None;
            prefill_state_visit(&self.plan, t, nl, ordinary, observed)
        } else {
            None
        };
        let Session { w, stream, ops, plan, gdn, qsa, ple_conv, s, capacity, lw, ls, pass, taps, rec, recording, mtp, ahead, lazy, .. } = self;
        // KV-3: a lazy verify's kernels, tables and records (the one it writes, the one before).
        let mut lz = match lazy.as_mut() {
            Some(Lazy { rows, attn_parts, tab, rec: [a, b], last, run: Some(segs), .. }) => Some(((&*rows, &*attn_parts), &*tab, *segs, if *last == 1 { (a, &*b) } else { (b, &*a) })),
            _ => None,
        };
        let sp = &w.spec;
        let (h, stn) = (sp.hidden, sp.hc.streams);
        let nt = t as u32;
        let shw = (h * stn) as usize;
        // L4 (ASTRAL_Q4_PF_F16S=1): a prefill launch on the lazy HC path keeps its streams in 16 bits; nothing may
        // read them on the host or past the layers (no loop, teacher, dump, trace or MTP), and every kernel on that path has a 16-bit form.
        s.xbf = s.xb.is_some()
            && t > 16
            && stn == 4
            && h == 2048
            && ops.q4.fast_small()
            && ops.gemv.p1_prefill().0
            && ops.gemv.bf16_f16()
            && lw.is_none()
            && teacher.is_none()
            && dump.is_none()
            && trace.is_none()
            && mtp.is_none();
        let xbf = s.xbf;
        match s.xb.as_mut().filter(|_| xbf) {
            Some(xb) => ops.q4.embed_streams(stream, &s.emb, xb, h, stn, nt)?,
            None => ops.q4.embed_streams(stream, &s.emb, &mut s.x, h, stn, nt)?,
        }
        s.n_ready = false;
        let mut ple_slot = 0;
        // LQ-PW05: the record's row widths and its next GDN visit.
        let mut gdn_rec = 0usize;
        // Q4-17R: decode and verify launches only (prefill reads its weights once per chunk at full width).
        let mut ahead = ahead.as_mut().filter(|_| t <= 8);
        for (vi, v) in plan.visits.iter().enumerate() {
            let li = v.visit as usize;
            let layer = &w.layers[v.weight_layer as usize];
            if let Some(a) = ahead.as_deref_mut() {
                let head = plan.visits.get(vi + 1).map(|n| &w.layers[n.weight_layer as usize]);
                a.launch(&ops.q4, stream, t, layer, head)?;
            }
            if let Some(f) = teacher
                && li > 0
            {
                stream.synchronize()?;
                let mut v = f(li);
                if v.len() != t * shw {
                    return Err(bad(format!("teacher input of layer {li}: {} values for {t} tokens", v.len())));
                }
                v.resize(s.x.len(), 0.0);
                s.x.copy_from_slice(&v)?;
            }
            // LQ-R01: the input of a core-start visit is the anchor (pass 0) or the previous pass's core
            // exit (later passes), copied here, after a teacher input, so that a teacher-forced visit reads
            // the reference's. An extra pass then enters the core through the workspace entry, and a mixer
            // runs before its layer; both read that exit.
            if let (Some(lw), Some(ls)) = (lw.as_ref(), ls.as_mut()) {
                if v.weight_layer == lw.core.start {
                    let keep = if pass[li] == 0 { &mut ls.anchor } else { &mut ls.exit };
                    keep.copy_range_from_async(0, &s.x, 0, t * shw, stream)?;
                }
                if pass[li] > 0 {
                    if v.weight_layer == lw.core.start {
                        lw.entry(ops, stream, sp, s, ls, pass[li], nt)?;
                    }
                    if let Some(m) = lw.mixers.iter().find(|m| m.layer == v.weight_layer)
                        && lw.fault != LoopFault::NoMix
                    {
                        lw.mix(m, ops, stream, sp, s, ls, pass[li], nt)?;
                    }
                }
            }
            let mut entry = dump.as_deref_mut().and_then(|d| d.iter_mut().find(|e| e.layer == li));
            if let Some(e) = entry.as_deref_mut().filter(|e| !e.kept_only) {
                stream.synchronize()?;
                e.input.extend(s.x.to_vec_range(0, t * shw)?);
            }
            // LQ-R02's negative control `Shared`: an extra-pass visit on its weight layer's trunk state.
            let slot = match lw.as_ref() {
                Some(l) if l.fault == LoopFault::Shared && pass[li] > 0 => plan.visits.iter().find(|u| u.weight_layer == v.weight_layer).map_or(v.state_slot, |u| u.state_slot),
                _ => v.state_slot,
            } as usize;
            let mix = match v.kind {
                LayerKind::Gdn => &mut gdn[slot],
                LayerKind::Qsa => &mut qsa[slot],
            };
            let ple = if v.ple_inject {
                ple_slot += 1;
                Some(&mut ple_conv[ple_slot - 1])
            } else {
                None
            };
            let mut attn_in = entry.as_deref().is_some_and(|e| !e.kept_only).then(Vec::new);
            let tap = match (attn_in.as_mut(), v.tap.filter(|t| t.point == TapPoint::AttnInput), taps.as_mut()) {
                (Some(a), _, _) => TapDst::Host(a),
                (None, Some(t), Some(tp)) if !skip_taps => TapDst::Device { buf: &mut tp.cat, col: t.slot as usize * h as usize, stride: tp.stride },
                _ => TapDst::None,
            };
            // Q4-21: the MLP inject also normalises the next visit's attention streams, unless that visit
            // starts with a PLE inject or the loop / teacher machinery may rewrite the streams in between.
            let next_attn = plan.visits.get(vi + 1).filter(|n| !n.ple_inject && lw.is_none() && teacher.is_none()).map(|n| &w.layers[n.weight_layer as usize].attn_hc);
            // LQ-PW05: a verify in state-only mode keeps the inputs of this visit's in-place state updates (the GDN ones are
            // copied inside layer_forward, before the MoE phase).
            let (gdn_dst, ple_dst) = match (*recording, rec.as_mut()) {
                (true, Some(r)) => {
                    let g = if v.kind == LayerKind::Gdn {
                        gdn_rec += 1;
                        r.gdn.get_mut(gdn_rec - 1).map(|(q, ab)| (q, ab))
                    } else {
                        None
                    };
                    (g, if v.ple_inject { r.ple.get_mut(ple_slot - 1) } else { None })
                }
                _ => (None, None),
            };
            let visit = lz.as_mut().map(|((k, attn_parts), tab, segs, (cur, prev))| {
                if v.kind == LayerKind::Gdn {
                    gdn_rec += 1;
                }
                LazyVisit {
                    k,
                    attn_parts,
                    tab,
                    base,
                    segs: *segs,
                    gdn: if v.kind == LayerKind::Gdn { cur.gdn.get_mut(gdn_rec - 1).zip(prev.gdn.get(gdn_rec - 1)) } else { None },
                    ple: if v.ple_inject { cur.ple.get_mut(ple_slot - 1).zip(prev.ple.get(ple_slot - 1)) } else { None },
                }
            });
            s.route_visit = vi;
            layer_forward(ops, stream, sp, layer, mix, ple, s, *capacity, nt, tap, next_attn, gdn_dst, ple_dst, visit, state_visit == Some(vi))?;
            s.route_visit = ROUTE_LOG_VISITS;
            let is_qsa = matches!(layer.mixer, Mixer::Qsa { .. });
            if let Some(e) = entry {
                stream.synchronize()?;
                if !e.kept_only {
                    e.output.extend(s.x.to_vec_range(0, t * shw)?);
                    e.attn_in.extend(attn_in.unwrap_or_default());
                }
                if is_qsa {
                    e.kept.extend(kept_blocks(s, sp, t)?);
                }
            }
            if let Some(tr) = trace.as_deref_mut() {
                stream.synchronize()?;
                tr.layer_out.push(s.x.to_vec_range(0, t * shw)?);
                tr.router.push(s.rl.to_vec_range(0, t * sp.moe.experts as usize)?);
                if is_qsa {
                    let c = sp.qsa.compress as usize;
                    let p0 = (s.pos.to_vec()?[0]) as usize;
                    let lists = kept_blocks(s, sp, t)?
                        .into_iter()
                        .enumerate()
                        .map(|(j, blocks)| {
                            let p = p0 + j;
                            let mut v: Vec<usize> = blocks.iter().flat_map(|&b| (b as usize * c)..(b as usize * c + c)).collect();
                            v.extend((p + 1) / c * c..=p);
                            v
                        })
                        .collect();
                    tr.kept.push((li, lists));
                }
            }
        }
        // Q4-13M: the final streams of every token (the MTP block's h), before the final mixer.
        if let Some(m) = mtp.as_mut() {
            m.th.copy_range_from_async(0, &s.x, 0, t * shw, stream)?;
        }
        // Final mixer and the LM head for the last nl tokens.
        if nl > 0 {
            let fh = &w.final_hc;
            match s.xb.as_ref().filter(|_| xbf) {
                Some(xb) => ops.q4.rms_groups(stream, xb, shw, &fh.norm, &mut s.n, shw, h, stn, sp.rms_eps as f32, nt)?,
                None => ops.q4.rms_groups(stream, &s.x, shw, &fh.norm, &mut s.n, shw, h, stn, sp.rms_eps as f32, nt)?,
            }
            mm(ops, stream, &fh.dz, &s.n, &mut s.dz, t, &s.zero_ids)?;
            ops.q4.hc_mix(stream, &s.n, &s.dz, fh.dz.n as usize, &fh.up, sp.hc.lowrank, &mut s.inp, None, stn, h, nt)?;
            let last = s.inp.view((t - nl) * h as usize, nl * h as usize)?;
            mm(ops, stream, &w.lm_head, &last, &mut s.logits, nl, &s.zero_ids)?;
        }
        if let Some(a) = ahead {
            a.join(stream)?;
        }
        Ok(())
    }
}

/// Persistent host worker pool for gathering embedding and PLE rows directly into pinned staging
/// buffers without per-chunk OS thread spawns.
pub(super) struct HostRowPool {
    inner: astral_gpu::ScopedPool,
}

impl HostRowPool {
    pub(super) fn new(readers: usize) -> Self {
        Self { inner: astral_gpu::ScopedPool::new(readers) }
    }

    pub(super) fn max_workers(&self) -> usize {
        self.inner.max_workers()
    }

    pub(super) fn run_each<T: Send>(&self, items: &mut [T], f: impl Fn(&mut T) -> Result<()> + Sync) -> Result<()> {
        self.inner.run_each(items, f)
    }
}

pub(super) struct PleTables<'a> {
    pub(super) hash: &'a crate::qwen4::ple_hash::PleHash,
    pub(super) parts: &'a [TensorLoc],
    pub(super) rows_per_part: usize,
    pub(super) embed_dim: usize,
    pub(super) head_dim: usize,
}

pub(super) struct RowTables<'a> {
    pub(super) vocab: u32,
    pub(super) hidden: usize,
    pub(super) set: &'a SafetensorsSet,
    pub(super) emb_loc: &'a TensorLoc,
    pub(super) ple: Option<PleTables<'a>>,
    pub(super) maps: Option<&'a RowMaps>,
    pub(super) readers: usize,
}

impl<'a> RowTables<'a> {
    pub(super) fn new(w: &'a Weights, maps: Option<&'a RowMaps>) -> Self {
        let s = &w.spec;
        let ple_layer = w.layers.iter().find_map(|l| l.ple.as_ref());
        Self {
            vocab: s.vocab,
            hidden: s.hidden as usize,
            set: &w.set,
            emb_loc: &w.emb_loc,
            ple: ple_layer.map(|p| PleTables { hash: &p.hash, parts: &p.parts, rows_per_part: p.rows_per_part, embed_dim: s.ple.embed_dim as usize, head_dim: s.ple.head_dim() as usize }),
            maps,
            readers: ple_layer.map_or(8, |p| p.readers),
        }
    }
}

fn read_embed_chunk(toks: &[u32], out: &mut [u16], h: usize, set: &SafetensorsSet, emb_loc: &TensorLoc, maps: Option<&RowMaps>) -> Result<()> {
    let row_bytes = 2 * h;
    let mut b = if maps.is_none() { vec![0u8; row_bytes] } else { Vec::new() };
    for (&t, dst) in toks.iter().zip(out.chunks_exact_mut(h)) {
        let row = match maps.and_then(|m| m.row(m.emb, t as usize * row_bytes, row_bytes)) {
            Some(r) => r,
            None => {
                if b.is_empty() {
                    b.resize(row_bytes, 0);
                }
                set.read_located(emb_loc, u64::from(t) * row_bytes as u64, &mut b)?;
                &b
            }
        };
        for (d, c) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
            *d = u16::from_le_bytes(*c);
        }
    }
    Ok(())
}

fn read_ple_chunk(ids: &[i64], out: &mut [u8], ple: &PleTables<'_>, set: &SafetensorsSet, maps: Option<&RowMaps>) -> Result<()> {
    let (parts, rpp, d) = (ple.parts, ple.rows_per_part, ple.head_dim);
    for (&r, o) in ids.iter().zip(out.chunks_exact_mut(d)) {
        let (l, row) = usize::try_from(r).ok().and_then(|r| Some((parts.get(r / rpp)?, r % rpp))).ok_or_else(|| bad(format!("PLE row id {r}")))?;
        match maps.and_then(|m| m.row(*m.parts.get(r as usize / rpp)?, row * d, d)) {
            Some(b) => o.copy_from_slice(b),
            None => set.read_located(l, (row * d) as u64, o)?,
        }
    }
    Ok(())
}

/// Direct slice writer for embedding and PLE rows: dispatches both row tables across `pool`
/// directly into `emb_out` and `ple_out` with no intermediate `Vec` allocations.
///
/// Returns `(hist_out, emb_len, ple_len)` and records elapsed time via [`record_host_rows`].
pub(super) fn prepare_into(tables: &RowTables<'_>, pool: &HostRowPool, tokens: &[u32], hist: &[i64], emb_out: &mut [u16], ple_out: &mut [u8]) -> Result<(Vec<i64>, usize, usize)> {
    let t0 = std::time::Instant::now();
    if let Some(&t) = tokens.iter().find(|&&t| t >= tables.vocab) {
        return Err(bad(format!("token {t} outside the vocabulary")));
    }
    let h = tables.hidden;
    let emb_len = tokens.len() * h;
    if emb_out.len() < emb_len {
        return Err(bad(format!("embedding staging buffer too small: {} < {emb_len}", emb_out.len())));
    }
    let mut hist_out = hist.to_vec();
    let ple_len = if let Some(p) = &tables.ple {
        let ple_len = tokens.len() * p.embed_dim;
        let expected_ids = tokens.len() * p.hash.heads();
        if expected_ids * p.head_dim != ple_len {
            return Err(bad(format!("PLE: {expected_ids} row ids of {} bytes for {} tokens of {}", p.head_dim, tokens.len(), p.embed_dim)));
        }
        if ple_out.len() < ple_len {
            return Err(bad(format!("PLE staging buffer too small: {} < {ple_len}", ple_out.len())));
        }
        ple_len
    } else {
        0
    };
    if !tokens.is_empty() {
        let emb_work = tokens.len().div_ceil(EMB_ROWS_PER_READER);
        let ple_ids_len = tables.ple.as_ref().map_or(0, |p| tokens.len() * p.hash.heads());
        let ple_work = ple_ids_len.div_ceil(PLE_ROWS_PER_READER);
        let n = tables.readers.clamp(1, 64).min(emb_work.max(ple_work)).max(1).min(pool.max_workers());
        if n == 1 {
            read_embed_chunk(tokens, &mut emb_out[..emb_len], h, tables.set, tables.emb_loc, tables.maps)?;
            if let Some(p) = &tables.ple {
                let (parts, rpp, d, set, maps) = (p.parts, p.rows_per_part, p.head_dim, tables.set, tables.maps);
                let dst = &mut ple_out[..ple_len];
                p.hash.visit_u32_ids(&mut hist_out, tokens, |idx, r| -> Result<()> {
                    let o = &mut dst[idx * d..(idx + 1) * d];
                    let (l, row) = usize::try_from(r).ok().and_then(|r| Some((parts.get(r / rpp)?, r % rpp))).ok_or_else(|| bad(format!("PLE row id {r}")))?;
                    match maps.and_then(|m| m.row(*m.parts.get(r as usize / rpp)?, row * d, d)) {
                        Some(b) => o.copy_from_slice(b),
                        None => set.read_located(l, (row * d) as u64, o)?,
                    }
                    Ok(())
                })?;
            }
        } else {
            let per = tokens.len().div_ceil(n);
            if let Some(p) = &tables.ple {
                let ple_ids = p.hash.ids_u32(&mut hist_out, tokens);
                let heads = p.hash.heads();
                struct RowTask<'a> {
                    toks: &'a [u32],
                    emb: &'a mut [u16],
                    ids: &'a [i64],
                    ple: &'a mut [u8],
                }
                let mut tasks: Vec<RowTask<'_>> = tokens
                    .chunks(per)
                    .zip(emb_out[..emb_len].chunks_mut(per * h))
                    .zip(ple_ids.chunks(per * heads))
                    .zip(ple_out[..ple_len].chunks_mut(per * p.embed_dim))
                    .map(|(((toks, emb), ids), ple)| RowTask { toks, emb, ids, ple })
                    .collect();
                pool.run_each(&mut tasks, |t| {
                    read_embed_chunk(t.toks, t.emb, h, tables.set, tables.emb_loc, tables.maps)?;
                    read_ple_chunk(t.ids, t.ple, p, tables.set, tables.maps)
                })?;
            } else {
                let mut tasks: Vec<(&[u32], &mut [u16])> = tokens.chunks(per).zip(emb_out[..emb_len].chunks_mut(per * h)).collect();
                pool.run_each(&mut tasks, |(toks, emb_slice)| read_embed_chunk(toks, emb_slice, h, tables.set, tables.emb_loc, tables.maps))?;
            }
        }
    }
    let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    record_host_rows(ns);
    Ok((hist_out, emb_len, ple_len))
}

/// Gathers `tokens.len()` BF16 embedding rows of width `h` into a packed `Vec<u16>`.
///
/// Uses read-only `RowMaps` when available and falls back to pre-located `TensorLoc` `read_located`
/// (`pread`) with a per-thread scratch buffer otherwise. Splits across up to `readers` worker threads
/// when `tokens.len() > EMB_ROWS_PER_READER`.
#[cfg(test)]
pub(super) fn gather_embed_rows(tokens: &[u32], vocab: u32, h: usize, set: &SafetensorsSet, emb_loc: &TensorLoc, maps: Option<&RowMaps>, readers: usize) -> Result<Vec<u16>> {
    if let Some(&t) = tokens.iter().find(|&&t| t >= vocab) {
        return Err(bad(format!("token {t} outside the vocabulary")));
    }
    let mut rows = vec![0u16; tokens.len() * h];
    if tokens.is_empty() {
        return Ok(rows);
    }
    let n = readers.clamp(1, 64).min(tokens.len().div_ceil(EMB_ROWS_PER_READER)).max(1);
    if n == 1 {
        read_embed_chunk(tokens, &mut rows, h, set, emb_loc, maps)?;
    } else {
        let per = tokens.len().div_ceil(n);
        std::thread::scope(|sc| {
            let hs: Vec<_> = tokens.chunks(per).zip(rows.chunks_mut(per * h)).map(|(t, o)| sc.spawn(move || read_embed_chunk(t, o, h, set, emb_loc, maps))).collect();
            hs.into_iter().try_for_each(|h| h.join().map_err(|_| bad("embedding reader thread panicked".into()))?)
        })?;
    }
    Ok(rows)
}

#[cfg(test)]
mod last_state_tests {
    use super::*;
    use crate::qwen4::{config::tests::release, model_ref, plan::DraftTaps};

    #[test]
    fn pf_last_state_only_for_unobserved_trunk_qsa_without_a_last_tap() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let draft = DraftTaps { config_layer_ids: vec![19, 23, 27, 31, 35], style: TapStyle::NextAttnInput };
        let plan = ExecutionPlan::trunk(&s, Some(&draft)).unwrap();
        assert_eq!(plan.tap_writes(s.hidden as usize).iter().map(|t| t.visit).collect::<Vec<_>>(), [20, 24, 28, 32, 36]);
        let selected = |plan: &ExecutionPlan| prefill_state_visit(plan, 4096, 0, true, false);
        assert_eq!(selected(&plan), Some(39));
        assert_eq!(selected(&ExecutionPlan::trunk(&s, None).unwrap()), Some(39));
        assert_eq!(prefill_state_visit(&plan, 8, 0, true, false), None); // parallel lanes
        assert_eq!(prefill_state_visit(&plan, 4096, 1, true, false), None); // logits
        assert_eq!(prefill_state_visit(&plan, 16, 16, true, false), None); // graph shape
        assert_eq!(prefill_state_visit(&plan, 4096, 0, false, false), None); // MTP, loop, lazy or recording
        assert_eq!(prefill_state_visit(&plan, 4096, 0, true, true), None); // dumps, routes or diagnostics
        let last = DraftTaps { config_layer_ids: vec![38], style: TapStyle::NextAttnInput };
        assert_eq!(selected(&ExecutionPlan::trunk(&s, Some(&last)).unwrap()), None);
        let mut gdn = plan;
        gdn.visits.pop();
        assert_eq!(selected(&gdn), None);
    }

    /// The CPU oracle keeps the full raw key history. Change the last layer's selection and
    /// output on an unaligned prefix, then check both the saved state and its continuation.
    #[test]
    fn pf_last_state_keeps_the_next_block_and_logits_but_skipping_the_layer_does_not() {
        let fx = model_ref::tests::Fx::load();
        let model = fx.model();
        let last = model.layers.len() - 1;
        let mut changed = model.clone();
        let model_ref::Mixer::Qsa(q) = &mut changed.layers[last].mixer else { panic!("expected final QSA") };
        // Zero only the query rows of the index projection. The key rows must survive.
        q.index_qk[..q.index_heads * q.index_dim * q.hidden].fill(0.0);
        q.o_proj.fill(0.0);
        let tokens = fx.tokens();
        let (prefix, tail) = tokens.split_at(15);
        assert_eq!(prefix.len() % q.compress, 3);
        let (mut a, mut b) = (model.new_state(), model.new_state());
        let (full, altered) = (model.forward(&mut a, prefix), changed.forward(&mut b, prefix));
        assert_ne!(full.kept[last], altered.kept[last]);
        assert_ne!(full.layer_out[last], altered.layer_out[last]);
        assert_eq!(a, b);
        let mut missing = b.clone();
        missing.mixers[last] = None;
        let (expected, actual) = (model.forward(&mut a, tail), model.forward(&mut b, tail));
        assert_eq!(actual.kept, expected.kept);
        assert_eq!(actual.logits, expected.logits);
        assert_eq!(a, b);
        let skipped = model.forward(&mut missing, tail);
        assert_ne!(skipped.kept[last], expected.kept[last]);
        assert_ne!(skipped.logits, expected.logits);
    }
}
