// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Gated DeltaNet, hyper-connections and the router.

use super::*;

/// L4 (v3.0.444, B class) ASTRAL_Q4_HC_MIX_TC: `astral_q4_hc_mix_s4r256_tc` against the per-token `astral_q4_hc_mix_s4r256` at
/// 1, 2, 3, 5, 7 and 8 tokens (prefixes of the same 8) on Qwen4's shape: the inject scales bit for bit, the sub-layer inputs within
/// a relative rms error of 3e-3 (f16 SiLU table), and each token's inputs the same bits at every width.
pub(super) fn q4_hc_mix_tc_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = Qwen4Ops::new(&reg)?;
    q4.set_fast_small(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A44);
    let (s, h, r, ds) = (4usize, 2048usize, 256usize, 260usize);
    let up: Vec<u16> = rng.vec_f32(s * h * r, 0.25).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let du = DeviceBuffer::from_slice(ctx, &up)?;
    let n = DeviceBuffer::from_slice(ctx, &rng.vec_f32(8 * s * h, 1.0))?;
    let dz = DeviceBuffer::from_slice(ctx, &rng.vec_f32(8 * ds, 2.0))?;
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let (mut worst, mut inj_ok, mut inv_ok) = (0f64, true, true);
    let mut full: Option<Vec<f32>> = None;
    for t in [8usize, 1, 2, 3, 5, 7] {
        let mut res = Vec::new();
        for m in [8u32, 0] {
            q4.set_hc_mix_tc_min(m);
            let (mut inp, mut inj) = (DeviceBuffer::<f32>::zeroed(ctx, t * h)?, DeviceBuffer::<f32>::zeroed(ctx, t * s)?);
            q4.hc_mix(&stream, &n, &dz, ds, &du, r as u32, &mut inp, Some(&mut inj), s as u32, h as u32, t as u32)?;
            stream.synchronize()?;
            res.push((inp.to_vec()?, inj.to_vec()?));
        }
        q4.set_hc_mix_tc_min(8);
        let (num, den) = res[0].0.iter().zip(&res[1].0).fold((0f64, 0f64), |(nu, de), (p, q)| (nu + f64::from(p - q).powi(2), de + f64::from(*p).powi(2)));
        worst = worst.max((num / den.max(1e-30)).sqrt());
        inj_ok &= bits(&res[0].1, &res[1].1);
        match &full {
            None => full = Some(res[1].0.clone()),
            Some(f8) => inv_ok &= bits(&f8[..t * h], &res[1].0),
        }
    }
    out.push(exact(
        "astral_q4_hc_mix_s4r256_tc",
        "1 to 8 tokens s4r256: inject scales bit for bit, inputs relative rms error < 3e-3 vs the per-token kernel, the same bits at every width".to_string(),
        inj_ok && inv_ok && worst < 3e-3,
        Some(format!("worst relative rms error {worst:.3e}; inject bit for bit {inj_ok}; width invariant {inv_ok}")),
    ));
    Ok(())
}

/// Q4-14e: `astral_q4_hc_mix_tiled` against `astral_q4_hc_mix` bit for bit (the sub-layer input and the inject scales):
/// Qwen4's shape (4 streams, hidden 2048, lowrank 256) at launches of one partial tile, one full tile, a full and a
/// partial one, and several, without the inject scales (the final mixer), a lowrank that is not a multiple of 32 with
/// padded dz rows, a small shape, and 8 and 1 tokens (verify and decode: both settings take astral_q4_hc_mix).
pub(super) fn q4_hc_tile_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = astral_kernels::qwen4::Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x14E);
    let cases: [(u32, u32, u32, u32, usize, bool); 10] = [
        (4, 2048, 256, 8, 260, true),
        (4, 2048, 256, 9, 260, true),
        (4, 2048, 256, 32, 260, true),
        (4, 2048, 256, 33, 260, true),
        (4, 2048, 256, 128, 260, true),
        (4, 2048, 256, 128, 260, false),
        (4, 2048, 200, 37, 207, true),
        (2, 64, 32, 21, 34, true),
        (4, 2048, 256, 1, 260, true),
        (4, 2048, 96, 70, 100, false),
    ];
    for (s, h, r, t, ds, with_inj) in cases {
        let (su, hu, ru, tu) = (s as usize, h as usize, r as usize, t as usize);
        let n = DeviceBuffer::from_slice(ctx, &rng.vec_f32(tu * su * hu, 2.0))?;
        let dz = DeviceBuffer::from_slice(ctx, &rng.vec_f32(tu * ds, 3.0))?;
        let up: Vec<u16> = rng.vec_f32(su * hu * ru, 0.2).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let up = DeviceBuffer::from_slice(ctx, &up)?;
        let mut run = |tile: bool| -> Result<(Vec<f32>, Vec<f32>)> {
            q4.set_hc_tile(tile);
            let mut inp = DeviceBuffer::<f32>::zeroed(ctx, tu * hu)?;
            let mut inj = DeviceBuffer::<f32>::zeroed(ctx, tu * su)?;
            let ij: Option<&mut dyn DevMut<f32>> = if with_inj { Some(&mut inj) } else { None };
            q4.hc_mix(&stream, &n, &dz, ds, &up, r, &mut inp, ij, s, h, t)?;
            stream.synchronize()?;
            Ok((inp.to_vec()?, inj.to_vec()?))
        };
        let (a, b) = (run(false)?, run(true)?);
        let same = a.0.iter().zip(&b.0).all(|(x, y)| x.to_bits() == y.to_bits()) && a.1.iter().zip(&b.1).all(|(x, y)| x.to_bits() == y.to_bits());
        let nonzero = b.0.iter().filter(|v| **v != 0.0).count();
        let case = format!("streams {s} hidden {h} lowrank {r} tokens {t} dz stride {ds}{}: vs astral_q4_hc_mix, bit for bit", if with_inj { "" } else { ", no inject" });
        out.push(exact("astral_q4_hc_mix_tiled", case, same && nonzero > b.0.len() / 2, Some(format!("{nonzero} of {} outputs nonzero", b.0.len()))));
    }
    q4.set_hc_tile(true);
    Ok(())
}

/// Q4-21 ASTRAL_GDN_R8V / R8U: `astral_qw_gdn_recur8v` and `_recur8u{2,4,5}` bit for bit `astral_qw_gdn_recur8` on Qwen4's GDN shape:
/// outputs and the final state, from a nonzero state, with token counts that leave partial stages.
pub(super) fn gdn_r8_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen::{GdnShape, QwenOps};
    let reg = KernelRegistry::load(ctx)?;
    // recur8 (the reference), recur8v, recur8u2, recur8u4, recur8u5
    let mut ops = [QwenOps::new(&reg)?, QwenOps::new(&reg)?, QwenOps::new(&reg)?, QwenOps::new(&reg)?, QwenOps::new(&reg)?];
    for (o, (v, u)) in ops.iter_mut().zip([(false, 0u8), (true, 0), (true, 2), (true, 4), (true, 5)]) {
        o.set_gdn_r8(true);
        o.set_gdn_r8v(v);
        o.set_gdn_r8u(u);
    }
    let names = ["astral_qw_gdn_recur8", "astral_qw_gdn_recur8v", "astral_qw_gdn_recur8u2", "astral_qw_gdn_recur8u4", "astral_qw_gdn_recur8u5"];
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x6DC8);
    let sh = GdnShape { k_heads: 16, v_heads: 32, head_dim: 128 };
    let (vh, d, w) = (32usize, 128usize, sh.qkv_width() as usize);
    for &nt in &[37usize, 300, 2048, 4096] {
        let qkv = rng.vec_f32(nt * w, 1.0);
        let b = rng.vec_f32(nt * vh, 2.0);
        let a = rng.vec_f32(nt * vh, 2.0);
        let neg_a: Vec<f32> = rng.vec_f32(vh, 1.0).iter().map(|v| -(0.05 + v.abs())).collect();
        let dt = rng.vec_f32(vh, 0.5);
        let st0 = rng.vec_f32(vh * d * d, 0.05);
        let (db, da, dn, ddt) = (DeviceBuffer::from_slice(ctx, &b)?, DeviceBuffer::from_slice(ctx, &a)?, DeviceBuffer::from_slice(ctx, &neg_a)?, DeviceBuffer::from_slice(ctx, &dt)?);
        let mut res = Vec::new();
        let mut times = Vec::new();
        for o in &ops {
            let mut q = DeviceBuffer::from_slice(ctx, &qkv)?;
            let mut st = DeviceBuffer::from_slice(ctx, &st0)?;
            let (mut be, mut g) = (DeviceBuffer::<f32>::zeroed(ctx, nt * vh)?, DeviceBuffer::<f32>::zeroed(ctx, nt * vh)?);
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, nt * vh * d)?;
            o.gdn(&stream, sh, &mut q, &db, &da, vh, &dn, &ddt, &mut be, &mut g, &mut st, &mut y, nt as u32)?;
            stream.synchronize()?;
            res.push((y.to_vec()?, st.to_vec()?));
            // Timing (prep + recurrence, in place again: the values no longer matter).
            let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
            e0.record(&stream)?;
            for _ in 0..10 {
                o.gdn(&stream, sh, &mut q, &db, &da, vh, &dn, &ddt, &mut be, &mut g, &mut st, &mut y, nt as u32)?;
            }
            e1.record(&stream)?;
            stream.synchronize()?;
            times.push(f64::from(e0.elapsed_ms(&e1)?) * 100.0);
        }
        let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for i in 1..5 {
            out.push(exact(
                names[i],
                format!("GDN 16/32 heads, {nt} tokens: outputs and final state bit for bit astral_qw_gdn_recur8"),
                bits(&res[i].0, &res[0].0) && bits(&res[i].1, &res[0].1),
                Some(format!("prep + recurrence {:.1} us vs recur8 {:.1} us", times[i], times[0])),
            ));
        }
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_HC_MIX2: `astral_q4_hc_mix_mma2` (two blocks per SM) bit for bit `astral_q4_hc_mix_mma` on Qwen4's shape
/// (H 2048, rank 256) and on partial row tiles, with timing.
pub(super) fn hc_mix2_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let (mut g1, mut g2) = (Gemv::new(&reg)?, Gemv::new(&reg)?);
    g1.set_hc_mix2(false);
    g2.set_hc_mix2(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x4C2);
    for &(h, k, rows) in &[(2048usize, 256usize, 4096usize), (2048, 256, 300), (64, 64, 77)] {
        let up: Vec<u16> = rng.vec_f32(4 * h * k, 0.25).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let (du, da, dn) = (DeviceBuffer::from_slice(ctx, &up)?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(rows * k, 1.0))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(rows * 4 * h, 1.0))?);
        let mut res = Vec::new();
        for g in [&g1, &g2] {
            let mut o = DeviceBuffer::<f32>::zeroed(ctx, rows * h)?;
            g.hc_mix_mma(&stream, &du, &da, &dn, &mut o, h as u32, k as u32, rows as u32)?;
            stream.synchronize()?;
            let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
            e0.record(&stream)?;
            for _ in 0..20 {
                g.hc_mix_mma(&stream, &du, &da, &dn, &mut o, h as u32, k as u32, rows as u32)?;
            }
            e1.record(&stream)?;
            stream.synchronize()?;
            res.push((o.to_vec()?, f64::from(e0.elapsed_ms(&e1)?) * 50.0));
        }
        let same = res[0].0.iter().zip(&res[1].0).all(|(x, y)| x.to_bits() == y.to_bits());
        let nz = res[1].0.iter().filter(|v| **v != 0.0).count();
        out.push(exact(
            "astral_q4_hc_mix_mma2",
            format!("H {h}, rank {k}, {rows} rows: bit for bit astral_q4_hc_mix_mma"),
            same && nz > res[1].0.len() / 2,
            Some(format!("{:.1} us vs {:.1} us", res[1].1, res[0].1)),
        ));
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_HC_LAZY: `astral_q4_hc_inject_inv_2048` + `astral_gemm_bf16_f16_mn` + `astral_q4_hc_mix_mma_n` / `_mma2n` (streams
/// normalised as read) against `astral_q4_hc_inject_rms_2048` + `launch_tf32` + `hc_mix_mma` on the stored normalised streams: x,
/// the dz GEMM and the mix bit for bit, on Qwen4's shape (4 streams of 2048, dz 320 x 8192, rank 256), norm weights of 8192 and 2048.
pub(super) fn hc_lazy_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = Qwen4Ops::new(&reg)?;
    q4.set_fast_small(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A2E);
    let (s, h, r, nd) = (4usize, 2048usize, 256usize, 320usize);
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let raw: Vec<u8> = rng.vec_f32(nd * s * h, 0.05).iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
    let dzm = GemvMatrix::upload(ctx, GemvType::Bf16, nd as u32, (s * h) as u32, 1, &raw, &[], None)?;
    let up: Vec<u16> = rng.vec_f32(s * h * r, 0.25).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let du = DeviceBuffer::from_slice(ctx, &up)?;
    for &(nt, wl, mix2) in &[(1000usize, s * h, true), (37, h, false), (4096, s * h, true)] {
        let x0 = rng.vec_f32(nt * s * h, 1.0);
        let (dy, dinj) = (DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * h, 1.0))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * s, 0.5))?);
        let dw = DeviceBuffer::from_slice(ctx, &rng.vec_f32(wl, 1.0).iter().map(|v| 1.0 + 0.5 * v).collect::<Vec<f32>>())?;
        let da = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * r, 1.0))?;
        let mut g = Gemv::new(&reg)?;
        g.set_bf16_l(true, true);
        g.set_hc_mix2(mix2);
        // Reference: inject + normalise, then the stored n.
        let (mut xa, mut n) = (DeviceBuffer::from_slice(ctx, &x0)?, DeviceBuffer::<f32>::zeroed(ctx, nt * s * h)?);
        let fused = q4.hc_inject_rms(&stream, &mut xa, &dy, &dinj, &dw, &mut n, s as u32, h as u32, 1e-6, nt as u32)?;
        let (mut dza, mut ina) = (DeviceBuffer::<f32>::zeroed(ctx, nt * nd)?, DeviceBuffer::<f32>::zeroed(ctx, nt * h)?);
        g.launch_tf32(&stream, &dzm, &n, (s * h) as u32, &mut dza, nt as u32)?;
        g.hc_mix_mma(&stream, &du, &da, &n, &mut ina, h as u32, r as u32, nt as u32)?;
        // Lazy: inject + 1 / rms, consumers normalise as they read.
        let (mut xb, mut inv) = (DeviceBuffer::from_slice(ctx, &x0)?, DeviceBuffer::<f32>::zeroed(ctx, nt * s)?);
        let lz = q4.hc_inject_inv(&stream, &mut xb, &dy, &dinj, &mut inv, s as u32, h as u32, 1e-6, nt as u32)?;
        let (mut dzb, mut inb) = (DeviceBuffer::<f32>::zeroed(ctx, nt * nd)?, DeviceBuffer::<f32>::zeroed(ctx, nt * h)?);
        g.launch_bf16_norm(&stream, &dzm, &xb, &inv, &dw, &mut dzb, nt as u32)?;
        g.hc_mix_mma_norm(&stream, &du, &da, &xb, &inv, &dw, &mut inb, r as u32, nt as u32)?;
        // Timing, 10 launches each (the outputs are rewritten with the same values): mn and mix_n, then _m / _l on the stored n.
        let ev: Vec<Event> = (0..4).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
        ev[0].record(&stream)?;
        for _ in 0..10 {
            g.launch_bf16_norm(&stream, &dzm, &xb, &inv, &dw, &mut dzb, nt as u32)?;
        }
        ev[1].record(&stream)?;
        for _ in 0..10 {
            g.hc_mix_mma_norm(&stream, &du, &da, &xb, &inv, &dw, &mut inb, r as u32, nt as u32)?;
        }
        ev[2].record(&stream)?;
        let mut dzc = DeviceBuffer::<f32>::zeroed(ctx, nt * nd)?;
        for _ in 0..10 {
            g.launch_tf32(&stream, &dzm, &n, (s * h) as u32, &mut dzc, nt as u32)?;
        }
        ev[3].record(&stream)?;
        stream.synchronize()?;
        let us = |a: usize| -> Result<f64> { Ok(f64::from(ev[a].elapsed_ms(&ev[a + 1])?) * 100.0) };
        let (t_dz, t_mix, t_ref) = (us(0)?, us(1)?, us(2)?);
        // ASTRAL_Q4_BF16_MW=1 / 2 / 3: the dz GEMM through astral_gemm_bf16_f16_mw / _mwr / _mw3 (32 rows x all 320 outputs per
        // block), 10 launches timed each.
        let mut mw = Vec::new();
        for v in [1u8, 2, 3, 4] {
            g.set_bf16_mw(v);
            let mut dzw = DeviceBuffer::<f32>::zeroed(ctx, nt * nd)?;
            g.launch_bf16_norm(&stream, &dzm, &xb, &inv, &dw, &mut dzw, nt as u32)?;
            ev[0].record(&stream)?;
            for _ in 0..10 {
                g.launch_bf16_norm(&stream, &dzm, &xb, &inv, &dw, &mut dzw, nt as u32)?;
            }
            ev[1].record(&stream)?;
            stream.synchronize()?;
            mw.push((v, us(0)?, dzw.to_vec()?));
        }
        g.set_bf16_mw(0);
        let (xa, xb, dza, dzb, ina, inb) = (xa.to_vec()?, xb.to_vec()?, dza.to_vec()?, dzb.to_vec()?, ina.to_vec()?, inb.to_vec()?);
        let nz = dzb.iter().filter(|v| **v != 0.0).count() > dzb.len() / 2 && inb.iter().filter(|v| **v != 0.0).count() > inb.len() / 2;
        out.push(exact(
            "astral_q4_hc_inject_inv_2048",
            format!("{nt} rows, norm weight {wl}, mix2 {mix2}: x, dz GEMM and mix bit for bit the stored normalised streams"),
            fused && lz && nz && bits(&xa, &xb) && bits(&dza, &dzb) && bits(&ina, &inb),
            Some(format!("x {}, dz {}, mix {}; dz (mn) {t_dz:.1} us vs stored n {t_ref:.1} us, mix {t_mix:.1} us", bits(&xa, &xb), bits(&dza, &dzb), bits(&ina, &inb))),
        ));
        for (v, t_mw, dzw) in &mw {
            out.push(exact(
                ["astral_gemm_bf16_f16_mw", "astral_gemm_bf16_f16_mwr", "astral_gemm_bf16_f16_mw3", "astral_gemm_bf16_f16_mw16"][*v as usize - 1],
                format!("{nt} rows, norm weight {wl}: the dz GEMM bit for bit astral_gemm_bf16_f16_mn (from 3,840 rows, else _mn itself)"),
                nz && bits(&dzb, dzw),
                Some(format!("mw{v} {t_mw:.1} us vs mn {t_dz:.1} us")),
            ));
        }
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_PREQ: `astral_q4_gated_norm_q8` / `astral_q4_mul_sigmoid_q8` quantising into the int8 GEMM's activations
/// ([`Gemv::launch_s8_with`]) bit for bit `gated_norm` / `mul_sigmoid` then [`Gemv::launch_tf32`] (which quantises), on Qwen4's
/// output projections (4096 -> 2048), with timing of the producer + GEMM pairs.
pub(super) fn preq_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::{NormGate, Qwen4Ops};
    let reg = KernelRegistry::load(ctx)?;
    let q4 = Qwen4Ops::new(&reg)?;
    let mut g = Gemv::new(&reg)?;
    g.set_dense_s8(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x9E0);
    let (n, k, vh, dv) = (2048usize, 4096usize, 32u32, 128u32);
    let raw = random_ggml(&mut rng, GemvType::Q8_0, 1, n, k);
    let (qs, aux) = astral_quant::repack_q8_0(&raw)?;
    let m = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &aux, None)?;
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    for &nt in &[300usize, 4096] {
        g.reserve_s8_workspace(ctx, k as u32, nt as u32)?;
        let zs = 2 * k;
        let (dx, dz, dw) =
            (DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 1.0))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * zs, 2.0))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(dv as usize, 1.0))?);
        let dgt = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 2.0))?;
        let fits = g.s8_per32(&m, nt as u32);
        let ev: Vec<Event> = (0..3).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
        // GDN output norm.
        let mut yn = DeviceBuffer::<f32>::zeroed(ctx, nt * k)?;
        let (mut ya, mut yb) = (DeviceBuffer::<f32>::zeroed(ctx, nt * n)?, DeviceBuffer::<f32>::zeroed(ctx, nt * n)?);
        ev[0].record(&stream)?;
        for _ in 0..10 {
            q4.gated_norm(&stream, &dx, &dz, zs, &dw, &mut yn, vh, dv, 1e-6, NormGate::Sigmoid, nt as u32)?;
            g.launch_tf32(&stream, &m, &yn, k as u32, &mut ya, nt as u32)?;
        }
        ev[1].record(&stream)?;
        for _ in 0..10 {
            g.launch_s8_with(&stream, &m, nt as u32, &mut yb, |qa| q4.gated_norm_q8(&stream, &dx, &dz, zs, &dw, qa, vh, dv, 1e-6, NormGate::Sigmoid, nt as u32))?;
        }
        ev[2].record(&stream)?;
        stream.synchronize()?;
        let (t0, t1) = (f64::from(ev[0].elapsed_ms(&ev[1])?) * 100.0, f64::from(ev[1].elapsed_ms(&ev[2])?) * 100.0);
        let (a, b) = (ya.to_vec()?, yb.to_vec()?);
        let nz = b.iter().filter(|v| **v != 0.0).count() > b.len() / 2;
        out.push(exact(
            "astral_q4_gated_norm_q8",
            format!("{nt} rows, 32 x 128 -> 2048: bit for bit gated_norm + launch_tf32"),
            fits && nz && bits(&a, &b),
            Some(format!("{t1:.1} us vs {t0:.1} us (norm + GEMM)")),
        ));
        // QSA output gate.
        let mut xa = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 1.0))?;
        let xb = DeviceBuffer::from_slice(ctx, &xa.to_vec()?)?;
        q4.mul_sigmoid(&stream, &mut xa, &dgt, nt * k)?;
        g.launch_tf32(&stream, &m, &xa, k as u32, &mut ya, nt as u32)?;
        g.launch_s8_with(&stream, &m, nt as u32, &mut yb, |qa| q4.mul_sigmoid_q8(&stream, &xb, &dgt, qa, k as u32, nt as u32))?;
        stream.synchronize()?;
        let (a, b) = (ya.to_vec()?, yb.to_vec()?);
        let nz = b.iter().filter(|v| **v != 0.0).count() > b.len() / 2;
        out.push(exact("astral_q4_mul_sigmoid_q8", format!("{nt} rows of {k} -> 2048: bit for bit mul_sigmoid + launch_tf32"), fits && nz && bits(&a, &b), None));
    }
    Ok(())
}

/// Only the current token rows of reusable MoE scratch belong to this launch.
fn same_qx_without_f16(qx: &QAct, rows: usize, want_q: &[i8], want_d: &[f32]) -> Result<bool> {
    let n = rows * qx.k as usize;
    if qx.has_f16() || qx.slots as usize != rows || want_q.len() != n || want_d.len() != n / 32 {
        return Ok(false);
    }
    let (q, d) = qx.to_host()?;
    Ok(&q[..n] == want_q && d[..n / 32].iter().zip(want_d).all(|(a, b)| a.to_bits() == b.to_bits()))
}

/// Q4-21 ASTRAL_Q4_MIX_Q: `hc_mix_mma{,_norm}_into` bit for bit the mix then `quantize` (mix output, int8 values, scales and f16
/// copy), and the int8 GEMM on its workspace fill (`s8_fill` + `launch_s8_filled`) bit for bit `launch_tf32` on the mix output.
pub(super) fn mix_q_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x31A9);
    let (s, h, r, n) = (4usize, 2048usize, 256usize, 1025usize);
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let up: Vec<u16> = rng.vec_f32(s * h * r, 0.25).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let du = DeviceBuffer::from_slice(ctx, &up)?;
    let raw = random_ggml(&mut rng, GemvType::Q8_0, 1, n, h);
    let (qs, aux) = astral_quant::repack_q8_0(&raw)?;
    let m = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, h as u32, 1, &qs, &aux, None)?;
    // Reuse each tile's scratch across the full block and its 37-row tail, without seeding one tile with the other's result.
    let (mut qx128, mut qx64) = (QAct::new(ctx, h as u32, 4096)?, QAct::new(ctx, h as u32, 4096)?);
    for &(nt, lazy, mix2) in &[(300usize, false, true), (4096, true, true), (37, true, false), (1000, false, false)] {
        let mut g = Gemv::new(&reg)?;
        g.set_hc_mix2(mix2);
        g.set_hc_mix64(false);
        g.set_dense_s8(true);
        g.reserve_s8_workspace(ctx, h as u32, nt as u32)?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * s * h, 1.0))?;
        let dinv = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * s, 0.5).iter().map(|v| 1.0 + v).collect::<Vec<f32>>())?;
        let dw = DeviceBuffer::from_slice(ctx, &rng.vec_f32(s * h, 1.0).iter().map(|v| 1.0 + 0.5 * v).collect::<Vec<f32>>())?;
        let da = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * r, 1.0))?;
        let (mut ia, mut ib) = (DeviceBuffer::<f32>::zeroed(ctx, nt * h)?, DeviceBuffer::<f32>::zeroed(ctx, nt * h)?);
        let (mut qa, mut qb) = (QAct::with_f16(ctx, h as u32, nt as u32)?, QAct::with_f16(ctx, h as u32, nt as u32)?);
        let ev: Vec<Event> = (0..3).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
        ev[0].record(&stream)?;
        for _ in 0..10 {
            match lazy {
                true => g.hc_mix_mma_norm(&stream, &du, &da, &dx, &dinv, &dw, &mut ia, r as u32, nt as u32)?,
                false => g.hc_mix_mma(&stream, &du, &da, &dx, &mut ia, h as u32, r as u32, nt as u32)?,
            }
            g.quantize(&stream, &ia, h as u32, nt as u32, &mut qa)?;
        }
        ev[1].record(&stream)?;
        for _ in 0..10 {
            match lazy {
                true => g.hc_mix_mma_norm_into(&stream, &du, &da, &dx, &dinv, &dw, &mut ib, r as u32, nt as u32, &mut qb)?,
                false => g.hc_mix_mma_into(&stream, &du, &da, &dx, &mut ib, h as u32, r as u32, nt as u32, &mut qb)?,
            }
        }
        ev[2].record(&stream)?;
        // Q4-21 ASTRAL_Q4_HC_MIX64: the same fused mix in 64-row blocks, bit for bit, 10 launches timed.
        let (mut i64b, mut q64) = (DeviceBuffer::<f32>::zeroed(ctx, nt * h)?, QAct::with_f16(ctx, h as u32, nt as u32)?);
        g.set_hc_mix64(true);
        let ev64: Vec<Event> = (0..2).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
        ev64[0].record(&stream)?;
        for _ in 0..10 {
            match lazy {
                true => g.hc_mix_mma_norm_into(&stream, &du, &da, &dx, &dinv, &dw, &mut i64b, r as u32, nt as u32, &mut q64)?,
                false => g.hc_mix_mma_into(&stream, &du, &da, &dx, &mut i64b, h as u32, r as u32, nt as u32, &mut q64)?,
            }
        }
        ev64[1].record(&stream)?;
        g.set_hc_mix64(false);
        // The int8 GEMM on the workspace the mix filled vs launch_tf32 (quantising the stored mix output itself).
        let (mut ya, mut yb) = (DeviceBuffer::<f32>::zeroed(ctx, nt * n)?, DeviceBuffer::<f32>::zeroed(ctx, nt * n)?);
        let fits = g.s8_per32(&m, nt as u32);
        g.launch_tf32(&stream, &m, &ia, h as u32, &mut ya, nt as u32)?;
        if fits {
            let mut ic = DeviceBuffer::<f32>::zeroed(ctx, nt * h)?;
            let f = g.s8_fill(h as u32, nt as u32, |q| match lazy {
                true => g.hc_mix_mma_norm_into(&stream, &du, &da, &dx, &dinv, &dw, &mut ic, r as u32, nt as u32, q),
                false => g.hc_mix_mma_into(&stream, &du, &da, &dx, &mut ic, h as u32, r as u32, nt as u32, q),
            })?;
            g.launch_s8_filled(&stream, &m, nt as u32, &mut yb, f)?;
        }
        stream.synchronize()?;
        let us = |a: usize| -> Result<f64> { Ok(f64::from(ev[a].elapsed_ms(&ev[a + 1])?) * 100.0) };
        let (t_ref, t_q) = (us(0)?, us(1)?);
        let (ia, ib) = (ia.to_vec()?, ib.to_vec()?);
        let ((aq, ad), (bq, bd)) = (qa.to_host()?, qb.to_host()?);
        let (ah, bh) = (qa.f16_to_host()?, qb.f16_to_host()?);
        let same_q = aq == bq && bits(&ad, &bd) && ah == bh;
        let nz = ib.iter().filter(|v| **v != 0.0).count() > ib.len() / 2 && bd.iter().filter(|v| **v != 0.0).count() > bd.len() / 2;
        let (ya, yb) = (ya.to_vec()?, yb.to_vec()?);
        let gemm = !fits || (bits(&ya, &yb) && yb.iter().filter(|v| **v != 0.0).count() > yb.len() / 2);
        let t64 = f64::from(ev64[0].elapsed_ms(&ev64[1])?) * 100.0;
        let (c64, (cq, cd), ch) = (i64b.to_vec()?, q64.to_host()?, q64.f16_to_host()?);
        let same64 = bits(&ib, &c64) && cq == bq && bits(&cd, &bd) && ch == bh;
        out.push(exact(
            "astral_q4_hc_mix_mma64q",
            format!("{nt} rows, lazy {lazy}: the fused mix in 64-row blocks bit for bit the 128-row one (mix, int8, scales, f16)"),
            nz && same64,
            Some(format!("equal {same64}; 64-row {t64:.1} us vs {} {t_q:.1} us", if mix2 { "mix2" } else { "mix1" })),
        ));
        out.push(exact(
            "astral_q4_hc_mix_mma_q",
            format!("{nt} rows, lazy {lazy}, mix2 {mix2}: mix + per-32 int8 (values, scales, f16) bit for bit mix then quantize"),
            nz && bits(&ia, &ib) && same_q && gemm,
            Some(format!("mix {}, q {same_q}, int8 GEMM ({fits}) {gemm}; mix+quantize {t_ref:.1} us vs fused {t_q:.1} us", bits(&ia, &ib))),
        ));
        for (mix64, inp, q, d, qx) in [(false, &ib, &bq, &bd, &mut qx128), (true, &c64, &cq, &cd, &mut qx64)] {
            g.set_hc_mix64(mix64);
            let mut input = DeviceBuffer::<f32>::zeroed(ctx, nt * h)?;
            match lazy {
                true => g.hc_mix_mma_norm_into(&stream, &du, &da, &dx, &dinv, &dw, &mut input, r as u32, nt as u32, qx)?,
                false => g.hc_mix_mma_into(&stream, &du, &da, &dx, &mut input, h as u32, r as u32, nt as u32, qx)?,
            }
            let mut shared = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
            if fits {
                g.launch_q8_s8_l(&stream, &m, qx, nt as u32, &mut shared)?;
            } else {
                // A short tail's shared expert reads the mix output directly.
                g.launch_tf32(&stream, &m, &input, h as u32, &mut shared, nt as u32)?;
            }
            stream.synchronize()?;
            let same_inp = bits(inp, &input.to_vec()?);
            let planes = same_qx_without_f16(qx, nt, q, d)?;
            let same_shared = bits(&ya, &shared.to_vec()?) && ya.iter().any(|v| *v != 0.0);
            out.push(exact(
                "HC Mix qx",
                format!("{nt} rows, lazy {lazy}, mix2 {mix2}, mix64 {mix64}: omit qx.h and reuse qx for the shared projection where eligible"),
                nz && same_inp && planes && same_shared,
                Some(format!("input {same_inp}, q/d {planes}, slots {}, shared eligible {fits}, shared check {same_shared}", qx.slots)),
            ));
        }
    }
    Ok(())
}

/// L4 ASTRAL_Q4_PF_F16S (saturated at +-65504): the f16-stream kernels against their f32 forms. Readers (rms_groups_2048, ple_gate, the dz GEMM through
/// _mnh / _mwh / _mwrh, the lazy mixes _nh / _2nh / _nqh / _2nqh / _64nqh) on f16 streams bit for bit the f32 kernels on the same
/// values widened; writers (embed_streams, add, hc_inject, hc_inject_inv_2048, moe_combine_inject_inv_2048) store the f32 kernels'
/// results rounded to nearest even, and the inject 1 / rms within 4e-6 of the f64 value over the stored streams.
pub(super) fn pf_f16s_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = Qwen4Ops::new(&reg)?;
    q4.set_fast_small(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0xB16F);
    let (s, h, r, nd, k) = (4usize, 2048usize, 256usize, 320usize, 8usize);
    let (c, eps) = (s * h, 1e-6f32);
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let rnb = |f: f32| -> u16 {
        let u = f.to_bits();
        if u & 0x7fff_ffff > 0x7f80_0000 {
            return ((u >> 16) | 0x40) as u16;
        }
        ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
    };
    // The stream format's rounding and widening.
    let rn = |f: f32| astral_quant::f32_to_f16(f.clamp(-65504.0, 65504.0));
    let wide = |b: &[u16]| b.iter().map(|v| astral_quant::f16_to_f32(*v)).collect::<Vec<f32>>();
    let raw: Vec<u8> = rng.vec_f32(nd * c, 0.05).iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
    let dzm = GemvMatrix::upload(ctx, GemvType::Bf16, nd as u32, c as u32, 1, &raw, &[], None)?;
    let up: Vec<u16> = rng.vec_f32(c * r, 0.25).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let du = DeviceBuffer::from_slice(ctx, &up)?;
    let rms_ref = |x: &[f32], nt: usize| -> Vec<f64> {
        (0..nt * s).map(|i| 1.0 / (x[i * h..(i + 1) * h].iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / h as f64 + f64::from(eps)).sqrt()).collect()
    };
    let close = |a: &[f32], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| ((f64::from(*x) - y) / y).abs() < 4e-6);
    for &nt in &[37usize, 1000, 4096] {
        let xs: Vec<u16> = rng.vec_f32(nt * c, 1.0).iter().map(|v| rn(*v)).collect();
        let xw = wide(&xs);
        let (dxb, dxf) = (DeviceBuffer::from_slice(ctx, &xs)?, DeviceBuffer::from_slice(ctx, &xw)?);
        let dw = DeviceBuffer::from_slice(ctx, &rng.vec_f32(c, 1.0).iter().map(|v| 1.0 + 0.5 * v).collect::<Vec<f32>>())?;
        let dinv = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * s, 0.5).iter().map(|v| 1.0 + v).collect::<Vec<f32>>())?;
        let da = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * r, 1.0))?;
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, n);
        // Readers.
        let (mut na, mut nb) = (z(nt * c)?, z(nt * c)?);
        q4.rms_groups(&stream, &dxf, c, &dw, &mut na, c, h as u32, s as u32, eps, nt as u32)?;
        q4.rms_groups(&stream, &dxb, c, &dw, &mut nb, c, h as u32, s as u32, eps, nt as u32)?;
        let key = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * c, 1.0))?;
        let val = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * h, 1.0))?;
        let (nk, nq, nc) = (DeviceBuffer::from_slice(ctx, &rng.vec_f32(c, 1.0))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(c, 1.0))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(c, 1.0))?);
        let (mut ga, mut la, mut gb, mut lb) = (z(nt * c)?, z(nt * c)?, z(nt * c)?, z(nt * c)?);
        q4.ple_gate(&stream, &key, &dxf, &val, &nk, &nq, &nc, &mut ga, &mut la, s as u32, h as u32, eps, nt as u32)?;
        q4.ple_gate(&stream, &key, &dxb, &val, &nk, &nq, &nc, &mut gb, &mut lb, s as u32, h as u32, eps, nt as u32)?;
        let mut g = Gemv::new(&reg)?;
        g.set_bf16_l(true, true);
        let mut dz_ok = Vec::new();
        for mw in [0u8, 1, 2] {
            g.set_bf16_mw(mw);
            let (mut ya, mut yb) = (z(nt * nd)?, z(nt * nd)?);
            g.launch_bf16_norm(&stream, &dzm, &dxf, &dinv, &dw, &mut ya, nt as u32)?;
            g.launch_bf16_norm(&stream, &dzm, &dxb, &dinv, &dw, &mut yb, nt as u32)?;
            stream.synchronize()?;
            let (ya, yb) = (ya.to_vec()?, yb.to_vec()?);
            dz_ok.push(bits(&ya, &yb) && yb.iter().filter(|v| **v != 0.0).count() > yb.len() / 2);
        }
        g.set_bf16_mw(0);
        let mut mix_ok = Vec::new();
        for (mix2, mix64) in [(false, false), (true, false), (true, true)] {
            g.set_hc_mix2(mix2);
            g.set_hc_mix64(mix64);
            let (mut ia, mut ib) = (z(nt * h)?, z(nt * h)?);
            g.hc_mix_mma_norm(&stream, &du, &da, &dxf, &dinv, &dw, &mut ia, r as u32, nt as u32)?;
            g.hc_mix_mma_norm(&stream, &du, &da, &dxb, &dinv, &dw, &mut ib, r as u32, nt as u32)?;
            let (mut qa, mut qb) = (QAct::with_f16(ctx, h as u32, nt as u32)?, QAct::with_f16(ctx, h as u32, nt as u32)?);
            let (mut ja, mut jb) = (z(nt * h)?, z(nt * h)?);
            g.hc_mix_mma_norm_into(&stream, &du, &da, &dxf, &dinv, &dw, &mut ja, r as u32, nt as u32, &mut qa)?;
            g.hc_mix_mma_norm_into(&stream, &du, &da, &dxb, &dinv, &dw, &mut jb, r as u32, nt as u32, &mut qb)?;
            let (mut input, mut qx) = (z(nt * h)?, QAct::new(ctx, h as u32, nt as u32)?);
            g.hc_mix_mma_norm_into(&stream, &du, &da, &dxb, &dinv, &dw, &mut input, r as u32, nt as u32, &mut qx)?;
            stream.synchronize()?;
            let (ia, ib, ja, jb) = (ia.to_vec()?, ib.to_vec()?, ja.to_vec()?, jb.to_vec()?);
            let ((aq, ad), (bq, bd)) = (qa.to_host()?, qb.to_host()?);
            let same_q = aq == bq && bits(&ad, &bd) && qa.f16_to_host()? == qb.f16_to_host()?;
            mix_ok.push(bits(&ia, &ib) && bits(&ja, &jb) && same_q && ib.iter().filter(|v| **v != 0.0).count() > ib.len() / 2);
            let same_inp = bits(&jb, &input.to_vec()?);
            let planes = same_qx_without_f16(&qx, nt, &bq, &bd)?;
            out.push(exact(
                "HC Mix f16 streams",
                format!("{nt} rows, lazy mix2 {mix2}, mix64 {mix64}: same input and q/d with and without qx.h"),
                same_inp && planes && bq.iter().any(|v| *v != 0),
                Some(format!("input {same_inp}, q/d {planes}, slots {}", qx.slots)),
            ));
        }
        g.set_hc_mix2(false);
        g.set_hc_mix64(false);
        stream.synchronize()?;
        let (na, nb, ga, gb, la, lb) = (na.to_vec()?, nb.to_vec()?, ga.to_vec()?, gb.to_vec()?, la.to_vec()?, lb.to_vec()?);
        let readers = bits(&na, &nb) && bits(&ga, &gb) && bits(&la, &lb) && nb.iter().filter(|v| **v != 0.0).count() > nb.len() / 2;
        out.push(exact(
            "astral_q4_rms_groups_2048_h",
            format!("{nt} rows: rms_groups, ple_gate, dz GEMM (mn / mw / mwr) and lazy mixes (mix1 / mix2 / mix64, plain and into) on f16 streams bit for bit the f32 kernels on the widened values"),
            readers && dz_ok.iter().all(|v| *v) && mix_ok.iter().all(|v| *v),
            Some(format!("rms+ple {readers}, dz {dz_ok:?}, mix {mix_ok:?}")),
        ));
        // Writers.
        let e: Vec<u16> = rng.vec_f32(nt * h, 1.0).iter().map(|v| rnb(*v)).collect();
        let de = DeviceBuffer::from_slice(ctx, &e)?;
        let mut eb = DeviceBuffer::<u16>::zeroed(ctx, nt * c)?;
        q4.embed_streams(&stream, &de, &mut eb, h as u32, s as u32, nt as u32)?;
        let dy = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * c, 1.0))?;
        let (mut aa, mut ab) = (DeviceBuffer::from_slice(ctx, &xw)?, DeviceBuffer::from_slice(ctx, &xs)?);
        q4.add(&stream, &mut aa, &dy, nt * c)?;
        q4.add(&stream, &mut ab, &dy, nt * c)?;
        let (dyh, dinj) = (DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * h, 1.0))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * s, 0.5))?);
        let (mut ha, mut hb) = (DeviceBuffer::from_slice(ctx, &xw)?, DeviceBuffer::from_slice(ctx, &xs)?);
        q4.hc_inject(&stream, &mut ha, &dyh, &dinj, s as u32, h as u32, nt as u32)?;
        q4.hc_inject(&stream, &mut hb, &dyh, &dinj, s as u32, h as u32, nt as u32)?;
        let (mut va, mut vb, mut iva, mut ivb) = (DeviceBuffer::from_slice(ctx, &xw)?, DeviceBuffer::from_slice(ctx, &xs)?, z(nt * s)?, z(nt * s)?);
        let la1 = q4.hc_inject_inv(&stream, &mut va, &dyh, &dinj, &mut iva, s as u32, h as u32, eps, nt as u32)?;
        let lb1 = q4.hc_inject_inv(&stream, &mut vb, &dyh, &dinj, &mut ivb, s as u32, h as u32, eps, nt as u32)?;
        let dyk = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k * h, 1.0))?;
        let dwk = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 0.5))?;
        let (dsy, sgw) = (DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * h, 1.0))?, 3usize);
        let dsg = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * sgw, 1.0))?;
        let (mut ca, mut cb, mut ica, mut icb) = (DeviceBuffer::from_slice(ctx, &xw)?, DeviceBuffer::from_slice(ctx, &xs)?, z(nt * s)?, z(nt * s)?);
        let la2 = q4.moe_combine_inject_inv(&stream, &mut ca, &dyk, &dwk, k as u32, &dsy, &dsg, sgw, &dinj, &mut ica, s as u32, h as u32, eps, nt as u32)?;
        let lb2 = q4.moe_combine_inject_inv(&stream, &mut cb, &dyk, &dwk, k as u32, &dsy, &dsg, sgw, &dinj, &mut icb, s as u32, h as u32, eps, nt as u32)?;
        stream.synchronize()?;
        let rounded = |a: &[f32], b: &[u16]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| rn(*x) == *y);
        // The BF16 embedding rows in the stream format.
        let emb = eb.to_vec()? == (0..nt * c).map(|i| rn(f32::from_bits(u32::from(e[(i / c) * h + i % h]) << 16))).collect::<Vec<u16>>();
        let add = rounded(&aa.to_vec()?, &ab.to_vec()?);
        let inj = rounded(&ha.to_vec()?, &hb.to_vec()?);
        let vb = vb.to_vec()?;
        let inv1 = la1 && lb1 && rounded(&va.to_vec()?, &vb) && close(&ivb.to_vec()?, &rms_ref(&wide(&vb), nt));
        let cb = cb.to_vec()?;
        let inv2 = la2 && lb2 && rounded(&ca.to_vec()?, &cb) && close(&icb.to_vec()?, &rms_ref(&wide(&cb), nt));
        out.push(exact(
            "astral_q4_hc_inject_inv_2048_h",
            format!("{nt} rows: embed_streams, add, hc_inject, hc_inject_inv and moe_combine_inject_inv on f16 streams store the f32 results rounded to nearest even, 1 / rms of the stored streams"),
            emb && add && inj && inv1 && inv2,
            Some(format!("embed {emb}, add {add}, inject {inj}, inject_inv {inv1}, combine_inject_inv {inv2}")),
        ));
    }
    Ok(())
}

pub(super) fn qx_share_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_dense_s8(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x5EA);
    let (n, k) = (1025usize, 2048usize);
    let raw = random_ggml(&mut rng, GemvType::Q8_0, 1, n, k);
    let (qs, aux) = astral_quant::repack_q8_0(&raw)?;
    let m = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &aux, None)?;
    for &nt in &[300usize, 4096] {
        g.reserve_s8_workspace(ctx, k as u32, nt as u32)?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 1.0))?;
        let (mut ya, mut yb) = (DeviceBuffer::<f32>::zeroed(ctx, nt * n)?, DeviceBuffer::<f32>::zeroed(ctx, nt * n)?);
        let mut qx = QAct::with_f16(ctx, k as u32, nt as u32)?;
        let fits = g.s8_per32(&m, nt as u32);
        g.launch_tf32(&stream, &m, &dx, k as u32, &mut ya, nt as u32)?;
        g.quantize(&stream, &dx, k as u32, nt as u32, &mut qx)?;
        g.launch_q8_s8_l(&stream, &m, &qx, nt as u32, &mut yb)?;
        let (mut qd, mut yc) = (QAct::new(ctx, k as u32, nt as u32)?, DeviceBuffer::<f32>::zeroed(ctx, nt * n)?);
        g.quantize(&stream, &dx, k as u32, nt as u32, &mut qd)?;
        g.launch_q8_s8_l(&stream, &m, &qd, nt as u32, &mut yc)?;
        stream.synchronize()?;
        let (a, b) = (ya.to_vec()?, yb.to_vec()?);
        let same = a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits());
        let nz = b.iter().filter(|v| **v != 0.0).count() > b.len() / 2;
        out.push(exact(
            "astral_gemm_q8_0_s8_l",
            format!("Q8_0 n{n} k{k} t{nt}: the experts' activations (quantize with an f16 copy) bit for bit launch_tf32's own"),
            fits && same && nz,
            Some(format!("int8 path {fits}, equal {same}")),
        ));
        let (q, d) = qx.to_host()?;
        let planes = same_qx_without_f16(&qd, nt, &q, &d)?;
        let shared = b.iter().zip(yc.to_vec()?).all(|(x, y)| x.to_bits() == y.to_bits());
        out.push(exact(
            "astral_gemm_q8_0_s8_l",
            format!("Q8_0 n{n} k{k} t{nt}: shared gate/up from explicit quantization with and without qx.h"),
            fits && nz && planes && shared,
            Some(format!("q/d {planes}, slots {}, shared gate/up {shared}", qd.slots)),
        ));
    }
    Ok(())
}

/// L1 (v3.0.425) ASTRAL_Q4_ROUTER_FUSE: `astral_q4_router_fused_r{4,8}` bit for bit the BF16 router GEMV (`launch_ids`, warp a
/// row) + `router` (fast_small) + `quantize` of the same rows: logits, ids, weights, int8 values and scales, 1 to 8 tokens at
/// 128 and 256 experts over 2048, top 8; each case launches twice (the counter is set back by the kernel), with timing. The
/// `ASTRAL_Q4_ROUTER_FUSE=2` kernels (`astral_q4_router_fused_x{4,8}`, picks by warp reductions) must give the same bits too,
/// also on a 256-expert router whose second half repeats rows of the first (equal logits: the smallest index wins).
pub(super) fn router_fused_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_launch_invariant(true);
    let mut q4 = Qwen4Ops::new(&reg)?;
    q4.set_fast_small(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x2F05);
    let (kd, top) = (2048usize, 8usize);
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    for &(e, dup) in &[(128usize, false), (256, false), (256, true)] {
        let mut raw = random_ggml(&mut rng, GemvType::Bf16, 1, e, kd);
        if dup {
            // Row r of the first half again at r + e / 2 (same lane) or e - r (another lane).
            let rb = kd * 2;
            for r in 0..e / 2 {
                let d = if r % 2 == 0 { r + e / 2 } else { e - r };
                raw.copy_within(r * rb..(r + 1) * rb, d * rb);
            }
        }
        let m = GemvMatrix::upload(ctx, GemvType::Bf16, e as u32, kd as u32, 1, &raw, &[], None)?;
        let mut cnt = DeviceBuffer::<u32>::zeroed(ctx, 1)?;
        for nt in [1usize, 2, 3, 4, 5, 8] {
            let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * kd, 1.0))?;
            let zid = DeviceBuffer::<i32>::zeroed(ctx, nt)?;
            let warp_rows = g.bf16_warp_rows(&m, nt as u32);
            let (mut la, mut ia, mut wa) = (DeviceBuffer::<f32>::zeroed(ctx, nt * e)?, DeviceBuffer::<i32>::zeroed(ctx, nt * top)?, DeviceBuffer::<f32>::zeroed(ctx, nt * top)?);
            let (mut lb, mut ib, mut wb) = (DeviceBuffer::<f32>::zeroed(ctx, nt * e)?, DeviceBuffer::<i32>::zeroed(ctx, nt * top)?, DeviceBuffer::<f32>::zeroed(ctx, nt * top)?);
            let (mut qa, mut qb) = (QAct::new(ctx, kd as u32, 8)?, QAct::new(ctx, kd as u32, 8)?);
            let ev: Vec<Event> = (0..3).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
            ev[0].record(&stream)?;
            for _ in 0..2 {
                g.launch_ids(&stream, &m, &dx, kd as u32, &mut la, &zid)?;
                q4.router(&stream, &la, e as u32, top as u32, true, &mut ia, &mut wa, nt as u32)?;
                g.quantize(&stream, &dx, kd as u32, nt as u32, &mut qa)?;
            }
            ev[1].record(&stream)?;
            let mut same = true;
            for rep in 0..2 {
                q4.router_fused(&stream, &m, &dx, &mut lb, top as u32, true, &mut ib, &mut wb, nt as u32, &mut cnt, Some(&mut qb))?;
                if rep == 0 {
                    stream.synchronize()?;
                    same &= ib.to_vec()? == ia.to_vec()? && bits(&wb.to_vec()?, &wa.to_vec()?);
                    lb.copy_from_slice(&vec![0f32; nt * e])?;
                }
            }
            ev[2].record(&stream)?;
            stream.synchronize()?;
            let (t0, t1) = (f64::from(ev[0].elapsed_ms(&ev[1])?) * 500.0, f64::from(ev[1].elapsed_ms(&ev[2])?) * 500.0);
            let (sl, si, sw) = (bits(&la.to_vec()?, &lb.to_vec()?), ia.to_vec()? == ib.to_vec()?, bits(&wa.to_vec()?, &wb.to_vec()?));
            let ((aq, ad), (bq, bd)) = (qa.to_host()?, qb.to_host()?);
            let n = nt * kd;
            let (sq, sd) = (aq[..n] == bq[..n], bits(&ad[..n / 32], &bd[..n / 32]));
            let c = cnt.to_vec()?[0];
            let ids_ok = ib.to_vec()?.iter().all(|&i| (0..e as i32).contains(&i));
            q4.set_router_sel(true);
            let (mut lc, mut ic, mut wc, mut qc) =
                (DeviceBuffer::<f32>::zeroed(ctx, nt * e)?, DeviceBuffer::<i32>::zeroed(ctx, nt * top)?, DeviceBuffer::<f32>::zeroed(ctx, nt * top)?, QAct::new(ctx, kd as u32, 8)?);
            q4.router_fused(&stream, &m, &dx, &mut lc, top as u32, true, &mut ic, &mut wc, nt as u32, &mut cnt, Some(&mut qc))?;
            q4.set_router_sel(false);
            stream.synchronize()?;
            let sel = bits(&la.to_vec()?, &lc.to_vec()?) && ia.to_vec()? == ic.to_vec()? && bits(&wa.to_vec()?, &wc.to_vec()?) && cnt.to_vec()?[0] == 0;
            out.push(exact(
                "astral_q4_router_fused",
                format!("{e} experts x {kd}{}, top {top}, {nt} tokens: bit for bit launch_ids (BF16) + router + quantize", if dup { " (repeated rows)" } else { "" }),
                warp_rows && same && sl && si && sw && sq && sd && c == 0 && ids_ok && sel,
                Some(format!("warp rows {warp_rows}, logits {sl}, ids {si}, weights {sw}, int8 {sq}, scales {sd}, counter {c}, redux picks {sel}; {t1:.1} us vs {t0:.1} us")),
            ));
        }
    }
    // Check both norm = true and norm = false across router_reg, fallback astral_q4_router, router_fused (SEL=false),
    // and router_fused (SEL=true), and verify weights against the FP64 reference (model_ref::Moe::route) within 1e-6.
    {
        let (e, nt) = (256usize, 4usize);
        let raw = random_ggml(&mut rng, GemvType::Bf16, 1, e, kd);
        let m = GemvMatrix::upload(ctx, GemvType::Bf16, e as u32, kd as u32, 1, &raw, &[], None)?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * kd, 1.0))?;
        let zid = DeviceBuffer::<i32>::zeroed(ctx, nt)?;
        let mut cnt = DeviceBuffer::<u32>::zeroed(ctx, 1)?;
        let mut la = DeviceBuffer::<f32>::zeroed(ctx, nt * e)?;
        g.launch_ids(&stream, &m, &dx, kd as u32, &mut la, &zid)?;
        stream.synchronize()?;
        let logits_h = la.to_vec()?;
        for norm in [true, false] {
            let (mut ia, mut wa) = (DeviceBuffer::<i32>::zeroed(ctx, nt * top)?, DeviceBuffer::<f32>::zeroed(ctx, nt * top)?);
            let (mut ifb, mut wfb) = (DeviceBuffer::<i32>::zeroed(ctx, nt * top)?, DeviceBuffer::<f32>::zeroed(ctx, nt * top)?);
            let (mut lb, mut ib, mut wb) = (DeviceBuffer::<f32>::zeroed(ctx, nt * e)?, DeviceBuffer::<i32>::zeroed(ctx, nt * top)?, DeviceBuffer::<f32>::zeroed(ctx, nt * top)?);
            let (mut lc, mut ic, mut wc) = (DeviceBuffer::<f32>::zeroed(ctx, nt * e)?, DeviceBuffer::<i32>::zeroed(ctx, nt * top)?, DeviceBuffer::<f32>::zeroed(ctx, nt * top)?);
            q4.set_fast_small(true);
            q4.router(&stream, &la, e as u32, top as u32, norm, &mut ia, &mut wa, nt as u32)?;
            q4.set_fast_small(false);
            q4.router(&stream, &la, e as u32, top as u32, norm, &mut ifb, &mut wfb, nt as u32)?;
            q4.set_fast_small(true);
            q4.set_router_sel(false);
            q4.router_fused(&stream, &m, &dx, &mut lb, top as u32, norm, &mut ib, &mut wb, nt as u32, &mut cnt, None)?;
            q4.set_router_sel(true);
            q4.router_fused(&stream, &m, &dx, &mut lc, top as u32, norm, &mut ic, &mut wc, nt as u32, &mut cnt, None)?;
            q4.set_router_sel(false);
            stream.synchronize()?;
            let (ia_h, wa_h) = (ia.to_vec()?, wa.to_vec()?);
            let (ifb_h, wfb_h) = (ifb.to_vec()?, wfb.to_vec()?);
            let (ib_h, wb_h) = (ib.to_vec()?, wb.to_vec()?);
            let (ic_h, wc_h) = (ic.to_vec()?, wc.to_vec()?);
            let parity = ia_h == ifb_h && bits(&wa_h, &wfb_h) && ia_h == ib_h && bits(&wa_h, &wb_h) && ia_h == ic_h && bits(&wa_h, &wc_h);
            let mut ref_ids_ok = true;
            let mut max_err = 0.0f64;
            for t in 0..nt {
                let row = &logits_h[t * e..(t + 1) * e];
                let mx = row.iter().map(|&v| f64::from(v)).fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = row.iter().map(|&v| (f64::from(v) - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                let mut idx: Vec<usize> = (0..e).collect();
                idx.sort_by(|&a, &b| ex[b].total_cmp(&ex[a]).then(a.cmp(&b)));
                let mut top_w: Vec<f64> = idx[..top].iter().map(|&i| ex[i] / z).collect();
                if norm {
                    let s: f64 = top_w.iter().sum();
                    for w in &mut top_w {
                        *w /= s;
                    }
                }
                for r in 0..top {
                    if ia_h[t * top + r] != idx[r] as i32 {
                        ref_ids_ok = false;
                    }
                    max_err = max_err.max((f64::from(wa_h[t * top + r]) - top_w[r]).abs());
                }
            }
            out.push(exact(
                "astral_q4_router_ref",
                format!("{e} experts x {kd}, top {top}, {nt} tokens, norm={norm}: bit-exact parity across router variants and <= 1e-6 vs FP64 ref"),
                parity && ref_ids_ok && max_err <= 1e-6 && cnt.to_vec()?[0] == 0,
                Some(format!("parity {parity}, ref_ids {ref_ids_ok}, max_abs_err {max_err:.3e}")),
            ));
        }
    }
    Ok(())
}
