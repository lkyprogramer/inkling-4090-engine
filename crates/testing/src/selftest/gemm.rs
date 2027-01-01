// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! GEMV and GEMM kernels of every weight format.

use super::*;

/// L1 (v3.0.427, ASTRAL_Q4_HEAD=nvfp4): `astral_gemv_nvfp4_tc` against the f64 product of the dequantised NVFP4 planes, every slot of
/// 1- to 8-token launches bit for bit the 11-token launch's (two launches of 8 and 3), the planes independent of the quantiser's
/// threads and the tiles' round trip; with the GPU time of the 248,320-row shape against the Q8_0 GEMV.
pub(super) fn head_tc_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    const TOL: f64 = 1e-4;
    let reg = KernelRegistry::load(ctx)?;
    let g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x4EAD);
    let bf16 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect() };
    for &(n, k) in &[(1000usize, 2048usize), (4096, 1024)] {
        let w = bf16(&rng.vec_f32(n * k, 0.05));
        let (p, p1) = (astral_quant::quantize_bf16_nvfp4(&w, n, k, 4)?, astral_quant::quantize_bf16_nvfp4(&w, n, k, 1)?);
        let threads = p.qs == p1.qs && p.aux == p1.aux && p.mat_scale.to_bits() == p1.mat_scale.to_bits();
        let m = GemvMatrix::upload_head_tc(ctx, n as u32, k as u32, &p.qs, &p.aux, p.mat_scale)?;
        let (bq, ba, bs) = m.head_tc_planes()?;
        let round = bq == p.qs && ba == p.aux && bs.to_bits() == p.mat_scale.to_bits();
        // Value j of a 16-value block: byte j % 8, low nibble for j < 8; E2M1 x E4M3 block scale x matrix factor.
        let deq: Vec<f64> = (0..n * k)
            .map(|i| {
                let (r, c) = (i / k, i % k);
                let byte = p.qs[r * k / 2 + c / 16 * 8 + c % 8];
                let nib = if c % 16 < 8 { byte & 0xf } else { byte >> 4 };
                f64::from(astral_quant::e2m1_value(nib)) * f64::from(astral_quant::e4m3fn_value(p.aux[r * k / 16 + c / 16])) * f64::from(p.mat_scale)
            })
            .collect();
        let slots = 11usize;
        let xs = rng.vec_f32(slots * k, 1.0);
        let dx = DeviceBuffer::from_slice(ctx, &xs)?;
        let run = |t: usize| -> Result<Vec<f32>> {
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, t * n)?;
            let z = DeviceBuffer::<i32>::zeroed(ctx, t)?;
            g.launch_ids(&stream, &m, &dx, k as u32, &mut y, &z)?;
            stream.synchronize()?;
            y.to_vec()
        };
        let all = run(slots)?;
        let want: Vec<f32> = (0..slots * n)
            .map(|i| {
                let (s, r) = (i / n, i % n);
                (0..k).map(|c| deq[r * k + c] * f64::from(xs[s * k + c])).sum::<f64>() as f32
            })
            .collect();
        let error = compare(&all, &want);
        let mut inv = true;
        for t in [1usize, 2, 3, 5, 8] {
            inv &= run(t)?.iter().zip(&all).all(|(a, b)| a.to_bits() == b.to_bits());
        }
        out.push(CaseResult {
            kernel: "astral_gemv_nvfp4_tc",
            case: format!("NVFP4 head n{n} k{k}, 1 to 11 tokens: f64 reference, launch invariant, tiles round trip"),
            pass: threads && round && inv && error.max_scaled < TOL,
            error,
            tolerance: TOL,
            info: Some(format!("quantiser threads {threads}, tiles round trip {round}, launch invariant {inv}")),
        });
    }
    // The LM head's shape: GPU time of 4 launches each, 1 and 4 tokens, against the Q8_0 GEMV of a matrix of that shape
    // (patterned bytes: the time does not depend on the values).
    let (n, k) = (248_320usize, 2048usize);
    let pat = |len: usize, lo: usize, span: usize| -> Vec<u8> { (0..len).map(|i| (lo + (i * 131 + i / 7) % span) as u8).collect() };
    let m = GemvMatrix::upload_head_tc(ctx, n as u32, k as u32, &pat(n * k / 2, 0, 256), &pat(n * k / 16, 0x28, 0x20), 0.01)?;
    let q8_aux: Vec<u8> = (0..n * k / 32).flat_map(|i| (0x2000u16 + (i % 0x400) as u16).to_le_bytes()).collect();
    let q8 = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &pat(n * k, 0, 256), &q8_aux, None)?;
    let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(4 * k, 1.0))?;
    let mut y = DeviceBuffer::<f32>::zeroed(ctx, 4 * n)?;
    let mut times = Vec::new();
    for t in [1usize, 4] {
        let z = DeviceBuffer::<i32>::zeroed(ctx, t)?;
        let mut time = |mm: &GemvMatrix| -> Result<f64> {
            g.launch_ids(&stream, mm, &dx, k as u32, &mut y, &z)?;
            let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
            e0.record(&stream)?;
            for _ in 0..4 {
                g.launch_ids(&stream, mm, &dx, k as u32, &mut y, &z)?;
            }
            e1.record(&stream)?;
            stream.synchronize()?;
            Ok(f64::from(e0.elapsed_ms(&e1)?) * 250.0)
        };
        let (tn, tq) = (time(&m)?, time(&q8)?);
        times.push(format!("{t} tokens {tn:.0} us (Q8_0 {tq:.0} us)"));
    }
    out.push(exact("astral_gemv_nvfp4_tc", format!("NVFP4 head n{n} k{k}: GPU time"), true, Some(times.join(", "))));
    Ok(())
}

/// L1 (v3.0.428, ASTRAL_Q4_HEAD=hybrid): a split head against its parts, launches of 1, 2, 3, 5, 8 and 11 tokens (two groups):
/// its Q8_0 rows bit for bit those rows of the Q8_0 matrix of all rows (the dense head), its other rows bit for bit the
/// tensor-core NVFP4 matrix of those rows alone (`astral_gemv_head_scatter` puts each value at its token id).
pub(super) fn head_split_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x5B17);
    let (n, k) = (3000usize, 1024usize);
    let w: Vec<f32> = rng.vec_f32(n * k, 0.05).iter().map(|x| f32::from_bits(x.to_bits() & 0xffff_0000)).collect();
    let rb = k / 32 * 34;
    let q8 = |set: &[u32]| -> Result<GemvMatrix> {
        let mut blocks = vec![0u8; set.len() * rb];
        for (i, &r) in set.iter().enumerate() {
            astral_quant::quantize_q8_0_into(&w[r as usize * k..(r as usize + 1) * k], &mut blocks[i * rb..(i + 1) * rb])?;
        }
        let (qs, sc) = astral_quant::repack_q8_0(&blocks)?;
        GemvMatrix::upload(ctx, GemvType::Q8_0, set.len() as u32, k as u32, 1, &qs, &sc, None)
    };
    let nv = |set: &[u32]| -> Result<GemvMatrix> {
        let b: Vec<u8> = set.iter().flat_map(|&r| w[r as usize * k..(r as usize + 1) * k].iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())).collect();
        let p = astral_quant::quantize_bf16_nvfp4(&b, set.len(), k, 4)?;
        GemvMatrix::upload_head_tc(ctx, set.len() as u32, k as u32, &p.qs, &p.aux, p.mat_scale)
    };
    let pick = |r: u32| r % 3 == 1 || r.is_multiple_of(7);
    let all: Vec<u32> = (0..n as u32).collect();
    let rows: Vec<u32> = all.iter().copied().filter(|&r| pick(r)).collect();
    let rest: Vec<u32> = all.iter().copied().filter(|&r| !pick(r)).collect();
    let (dense, alone) = (q8(&all)?, nv(&rest)?);
    let split = GemvMatrix::upload_head_split(ctx, n as u32, q8(&rows)?, nv(&rest)?, rows.clone())?;
    let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(11 * k, 1.0))?;
    let run = |m: &GemvMatrix, t: usize| -> Result<Vec<f32>> {
        let mut y = DeviceBuffer::<f32>::zeroed(ctx, t * m.n as usize)?;
        let z = DeviceBuffer::<i32>::zeroed(ctx, t)?;
        g.launch_ids(&stream, m, &dx, k as u32, &mut y, &z)?;
        stream.synchronize()?;
        y.to_vec()
    };
    let (mut bad_q8, mut bad_nv) = (0usize, 0usize);
    for t in [1usize, 2, 3, 5, 8, 11] {
        let (ys, yd, yn) = (run(&split, t)?, run(&dense, t)?, run(&alone, t)?);
        for s in 0..t {
            bad_q8 += rows.iter().filter(|&&r| ys[s * n + r as usize].to_bits() != yd[s * n + r as usize].to_bits()).count();
            bad_nv += rest.iter().enumerate().filter(|&(i, &r)| ys[s * n + r as usize].to_bits() != yn[s * rest.len() + i].to_bits()).count();
        }
    }
    out.push(exact(
        "astral_gemv_head_scatter",
        format!("split head n{n} k{k} ({} Q8_0 rows), 1 to 11 tokens: the dense Q8_0 head's rows and the NVFP4 rows' own matrix", rows.len()),
        bad_q8 == 0 && bad_nv == 0,
        Some(format!("Q8_0 values differing {bad_q8}, NVFP4 values differing {bad_nv}")),
    ));
    // The kernels that read plain rows refuse a head in parts or tiles (its `qs` holds a placeholder or tiles).
    let mut y = DeviceBuffer::<f32>::zeroed(ctx, 11 * n)?;
    let took = [&split, &alone].map(|m| Gemv::tf32_fits(m, k as u32) || g.launch_tf32(&stream, m, &dx, k as u32, &mut y, 11).is_ok());
    out.push(exact("GemvMatrix::plain_rows", format!("split and tiled heads n{n} k{k}: refused by the TF32 GEMM"), took == [false, false], Some(format!("taken {took:?}"))));
    Ok(())
}

/// L4 (v3.0.445, B class): `astral_gemv_bf16_mma` against `launch_ids` (the bf16 GEMV) on the HC dz shape (260 rows of 8192) and
/// on 40 rows of 4096 (a partial block of 16), 1 to 8 tokens: relative rms error < 2e-3, and each token's outputs the same bits
/// at every width.
pub(super) fn bf16_mma_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x0B45);
    let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(8 * 8192, 1.0))?;
    let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let (mut worst, mut var) = (0f64, 0usize);
    for (n, k) in [(260usize, 8192usize), (40, 4096)] {
        let raw = random_ggml(&mut rng, GemvType::Bf16, 1, n, k);
        let m = GemvMatrix::upload(ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], None)?;
        let mut first: Option<Vec<f32>> = None;
        for t in [8usize, 1, 2, 3, 5] {
            let z = DeviceBuffer::<i32>::zeroed(ctx, t)?;
            let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, t * n)?, DeviceBuffer::<f32>::zeroed(ctx, t * n)?);
            g.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &z)?;
            g.launch_bf16_mma(&stream, &m, &dx, k as u32, &mut y1, t as u32)?;
            stream.synchronize()?;
            let (a, b) = (y0.to_vec()?, y1.to_vec()?);
            let (num, den) = a.iter().zip(&b).fold((0f64, 0f64), |(nu, de), (p, q)| (nu + f64::from(p - q).powi(2), de + f64::from(*p).powi(2)));
            worst = worst.max((num / den.max(1e-30)).sqrt());
            match &first {
                None => first = Some(b),
                Some(f8) => var += bits(&f8[..t * n], &b),
            }
        }
    }
    out.push(exact(
        "astral_gemv_bf16_mma",
        "bf16 n260 k8192 and n40 k4096, 1 to 8 tokens: relative rms error vs launch_ids < 2e-3, every width the same bits".to_string(),
        worst < 2e-3 && var == 0,
        Some(format!("worst relative rms error {worst:.3e}, values differing across widths {var}")),
    ));
    Ok(())
}

/// L4 (v3.0.435, ASTRAL_Q4_DENSE_Q6): a six-bit dense matrix (values in -31..=31, as ASTRAL_Q4_DENSE_LOW_MAX=31 makes them) packed
/// by `pack_q6_rows` against the same values in Q8_0, bit for bit: `launch_ids` of 1 to 8 tokens (the one-slot kernel, then the
/// shared-matrix kernels, 2 / 4 / 8 slots, with 1 and with 4 rows per warp as ASTRAL_Q8_WARP_ROWS sets them), and `launch_tf32`
/// of 12, 40 and 200 tokens (tf32 on the unpacked copy; f16 on the packed rows), 300 tokens (the int8 GEMM: s8_l on the unpacked
/// copy, s8_lw on the packed rows) and 1100 tokens (s8_l and s8_lw on the unpacked copy).
pub(super) fn q6_dense_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x0A66);
    let (n, k) = (4160usize, 2048usize);
    let w = rng.vec_f32(n * k, 0.05);
    let mut blocks = vec![0u8; n * k / 32 * 34];
    for (r, b) in w.chunks_exact(k).zip(blocks.chunks_exact_mut(k / 32 * 34)) {
        astral_quant::quantize_q8_0_into(r, b)?;
    }
    let (mut qs, sc) = astral_quant::repack_q8_0(&blocks)?;
    for v in qs.iter_mut() {
        *v = ((*v as i8) / 4).clamp(-31, 31) as u8; // six-bit values in the Q8_0 plane
    }
    let m8 = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &sc, None)?;
    let m6 = GemvMatrix::upload_q6(ctx, n as u32, k as u32, &astral_quant::pack_q6_rows(&qs, n, k)?, &sc)?;
    let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(1100 * k, 1.0))?;
    let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let mut notes = Vec::new();
    let mut bad = 0usize;
    for shared in [1u32, 8] {
        g.set_shared_rows(shared, 0)?;
        for t in [1usize, 2, 3, 4, 5, 8] {
            let z = DeviceBuffer::<i32>::zeroed(ctx, t)?;
            let run = |m: &GemvMatrix| -> Result<Vec<f32>> {
                let mut y = DeviceBuffer::<f32>::zeroed(ctx, t * n)?;
                g.launch_ids(&stream, m, &dx, k as u32, &mut y, &z)?;
                stream.synchronize()?;
                y.to_vec()
            };
            let (a, b) = (run(&m8)?, run(&m6)?);
            let d = bits(&a, &b);
            bad += d;
            if d > 0 {
                notes.push(format!("shared {shared} t {t}: {d}"));
            }
        }
    }
    // L4 (v3.0.442 / v3.0.443, B class): astral_gemv_q6_mma against launch_ids at 1 to 8 tokens (relative rms error, f16 activations) and
    // launch invariance (each token's row the same bits at every width), on the matrix and on its first 1025 rows (a partial
    // block of 16 rows).
    {
        let kb2 = k / 32 * 2;
        let m6t = GemvMatrix::upload_q6(ctx, 1025, k as u32, &astral_quant::pack_q6_rows(&qs[..1025 * k], 1025, k)?, &sc[..1025 * kb2])?;
        let (mut worst, mut var) = (0f64, 0usize);
        for (mm6, nn) in [(&m6, n), (&m6t, 1025usize)] {
            let mut first: Option<Vec<f32>> = None;
            for t in [8usize, 1, 2, 3, 5] {
                let z = DeviceBuffer::<i32>::zeroed(ctx, t)?;
                let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, t * nn)?, DeviceBuffer::<f32>::zeroed(ctx, t * nn)?);
                g.launch_ids(&stream, mm6, &dx, k as u32, &mut y0, &z)?;
                g.launch_q6_mma(&stream, mm6, &dx, k as u32, &mut y1, t as u32)?;
                stream.synchronize()?;
                let (a, b) = (y0.to_vec()?, y1.to_vec()?);
                let (num, den) = a.iter().zip(&b).fold((0f64, 0f64), |(nu, de), (p, q)| (nu + f64::from(p - q).powi(2), de + f64::from(*p).powi(2)));
                worst = worst.max((num / den.max(1e-30)).sqrt());
                match &first {
                    None => first = Some(b),
                    Some(f8) => var += bits(&f8[..t * nn], &b),
                }
            }
        }
        out.push(exact(
            "astral_gemv_q6_mma",
            format!("six-bit n{n} and n1025 k{k}, 1 to 8 tokens: relative rms error vs launch_ids < 2e-3, every width the same bits"),
            worst < 2e-3 && var == 0,
            Some(format!("worst relative rms error {worst:.3e}, values differing across widths {var}")),
        ));
    }
    // L4 (v3.0.478): the pipelined form (ASTRAL_Q4_Q6MMA_PIPE) against the 8-warp form bit for bit, at k 512 / 2048 / 4096 (2, 8 and
    // 16 chunks: fewer chunks than stages at 512), on 2048 rows and 1025 (a partial block of 16 rows), 1 to 8 tokens.
    {
        let (mut pipe_diff, mut taken) = (0usize, 0usize);
        for kk in [512usize, 2048, 4096] {
            let wk = rng.vec_f32(2048 * kk, 0.05);
            let mut bk = vec![0u8; 2048 * kk / 32 * 34];
            for (r, b) in wk.chunks_exact(kk).zip(bk.chunks_exact_mut(kk / 32 * 34)) {
                astral_quant::quantize_q8_0_into(r, b)?;
            }
            let (mut qk, sk) = astral_quant::repack_q8_0(&bk)?;
            for v in qk.iter_mut() {
                *v = ((*v as i8) / 4).clamp(-31, 31) as u8;
            }
            for nn in [2048usize, 1025] {
                let mm = GemvMatrix::upload_q6(ctx, nn as u32, kk as u32, &astral_quant::pack_q6_rows(&qk[..nn * kk], nn, kk)?, &sk[..nn * (kk / 32 * 2)])?;
                for t in [1usize, 2, 3, 5, 8] {
                    let mut ys = Vec::new();
                    for pipe in [false, true] {
                        g.set_q6_mma_pipe(pipe);
                        taken += usize::from(pipe && g.q6_mma_pipe_fits(&mm, &dx, kk as u32));
                        let mut y1 = DeviceBuffer::<f32>::zeroed(ctx, t * nn)?;
                        g.launch_q6_mma(&stream, &mm, &dx, kk as u32, &mut y1, t as u32)?;
                        stream.synchronize()?;
                        ys.push(y1.to_vec()?);
                    }
                    pipe_diff += bits(&ys[0], &ys[1]);
                }
            }
        }
        g.set_q6_mma_pipe(false);
        out.push(exact(
            "astral_gemv_q6_mma_p",
            "six-bit n2048 and n1025, k 512 / 2048 / 4096, 1 to 8 tokens: the pipelined form against astral_gemv_q6_mma bit for bit".to_string(),
            pipe_diff == 0 && taken == 30,
            Some(format!("values differing {pipe_diff}, pipelined launches {taken} of 30")),
        ));
    }
    g.set_dense_s8(true);
    g.reserve_s8_workspace(ctx, k as u32, 1100)?;
    for (f16, lw) in [(false, 0u8), (true, 1)] {
        g.set_q8_f16(f16);
        g.set_s8_lw(lw);
        for t in [12usize, 40, 200, 300, 1100] {
            let run = |m: &GemvMatrix| -> Result<Vec<f32>> {
                let mut y = DeviceBuffer::<f32>::zeroed(ctx, t * n)?;
                g.launch_tf32(&stream, m, &dx, k as u32, &mut y, t as u32)?;
                stream.synchronize()?;
                y.to_vec()
            };
            let (a, b) = (run(&m8)?, run(&m6)?);
            let d = bits(&a, &b);
            bad += d;
            if d > 0 || a.iter().all(|v| *v == 0.0) {
                notes.push(format!("gemm f16 {f16} lw {lw} t {t}: {d} (zero {})", a.iter().all(|v| *v == 0.0)));
            }
        }
    }
    out.push(exact(
        "astral_gemv_q6",
        format!(
            "six-bit dense n{n} k{k}: 1 to 8 tokens (one-slot and shared kernels) and 12 to 1100-token GEMMs (tf32 / f16 / s8_l / s8_lw) bit for bit Q8_0 ({} vs {} bytes)",
            m6.qs.bytes(),
            m8.qs.bytes()
        ),
        bad == 0 && notes.is_empty(),
        Some(if notes.is_empty() { "all equal".to_string() } else { notes.join("; ") }),
    ));
    Ok(())
}

/// Q4-21 ASTRAL_Q4_COMB_INJ: `astral_q4_moe_combine_inject_inv_2048` bit for bit `moe_combine` then `hc_inject_inv` (streams x
/// and 1 / rms), top-8 routed rows + gated shared row, 4 streams, with timing.
pub(super) fn comb_inj_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = Qwen4Ops::new(&reg)?;
    q4.set_fast_small(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0xC0B1);
    let (s, h, k, sgw) = (4usize, 2048usize, 8usize, 1025usize);
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    for &nt in &[37usize, 4096] {
        let x0 = rng.vec_f32(nt * s * h, 1.0);
        let dy = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k * h, 1.0))?;
        let dw = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 0.3))?;
        let dsy = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * h, 1.0))?;
        let dsg = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * sgw, 2.0))?;
        let dinj = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * s, 0.5))?;
        let (mut xa, mut ia, mut o) = (DeviceBuffer::from_slice(ctx, &x0)?, DeviceBuffer::<f32>::zeroed(ctx, nt * s)?, DeviceBuffer::<f32>::zeroed(ctx, nt * h)?);
        let (mut xb, mut ib) = (DeviceBuffer::from_slice(ctx, &x0)?, DeviceBuffer::<f32>::zeroed(ctx, nt * s)?);
        let ev: Vec<Event> = (0..3).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
        ev[0].record(&stream)?;
        q4.moe_combine(&stream, &dy, &dw, k as u32, &dsy, &dsg, sgw, &mut o, h as u32, nt as u32)?;
        let lz = q4.hc_inject_inv(&stream, &mut xa, &o, &dinj, &mut ia, s as u32, h as u32, 1e-6, nt as u32)?;
        ev[1].record(&stream)?;
        let fused = q4.moe_combine_inject_inv(&stream, &mut xb, &dy, &dw, k as u32, &dsy, &dsg, sgw, &dinj, &mut ib, s as u32, h as u32, 1e-6, nt as u32)?;
        ev[2].record(&stream)?;
        stream.synchronize()?;
        let (t0, t1) = (f64::from(ev[0].elapsed_ms(&ev[1])?) * 1000.0, f64::from(ev[1].elapsed_ms(&ev[2])?) * 1000.0);
        let (xa, xb, ia, ib) = (xa.to_vec()?, xb.to_vec()?, ia.to_vec()?, ib.to_vec()?);
        let (sx, si) = (bits(&xa, &xb), bits(&ia, &ib));
        let moved = xa.iter().zip(&x0).any(|(a, b)| a != b) && ia.iter().all(|v| v.is_finite() && *v > 0.0);
        out.push(exact(
            "astral_q4_moe_combine_inject_inv_2048",
            format!("{nt} tokens, top-{k} + shared, {s} streams: bit for bit moe_combine + hc_inject_inv"),
            lz && fused && sx && si && moved,
            Some(format!("x {sx}, inv {si}; {t1:.1} us vs {t0:.1} us (one launch each)")),
        ));
    }
    Ok(())
}

/// `ASTRAL_Q4_COMB_RMS`: `astral_q4_moe_combine_inject_rms_2048` bit for bit `moe_combine` then `hc_inject_rms` (streams and their
/// normalised rows), 1 to 8 tokens, with timing.
pub(super) fn comb_rms_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = Qwen4Ops::new(&reg)?;
    q4.set_fast_small(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0xC0B2);
    let (s, h, sgw) = (4usize, 2048usize, 1025usize);
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    for (nt, k) in [(1usize, 8usize), (3, 7), (8, 8)] {
        let x0 = rng.vec_f32(nt * s * h, 1.0);
        let up = |v: Vec<f32>| DeviceBuffer::from_slice(ctx, &v);
        let (dy, dw, dsy) = (up(rng.vec_f32(nt * k * h, 1.0))?, up(rng.vec_f32(nt * k, 0.3))?, up(rng.vec_f32(nt * h, 1.0))?);
        let (dsg, dinj, dn) = (up(rng.vec_f32(nt * sgw, 2.0))?, up(rng.vec_f32(nt * s, 0.5))?, up(rng.vec_f32(s * h, 1.0))?);
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, n);
        let (mut xa, mut xb, mut na, mut nb, mut o) = (up(x0.clone())?, up(x0.clone())?, z(nt * s * h)?, z(nt * s * h)?, z(nt * h)?);
        let ev: Vec<Event> = (0..3).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
        ev[0].record(&stream)?;
        q4.moe_combine(&stream, &dy, &dw, k as u32, &dsy, &dsg, sgw, &mut o, h as u32, nt as u32)?;
        let two = q4.hc_inject_rms(&stream, &mut xa, &o, &dinj, &dn, &mut na, s as u32, h as u32, 1e-6, nt as u32)?;
        ev[1].record(&stream)?;
        let one = q4.moe_combine_inject_rms(&stream, &mut xb, &dy, &dw, k as u32, &dsy, &dsg, sgw, &dinj, &dn, &mut nb, s as u32, h as u32, 1e-6, nt as u32)?;
        ev[2].record(&stream)?;
        stream.synchronize()?;
        let (t0, t1) = (f64::from(ev[0].elapsed_ms(&ev[1])?) * 1000.0, f64::from(ev[1].elapsed_ms(&ev[2])?) * 1000.0);
        let (xa, xb, na, nb) = (xa.to_vec()?, xb.to_vec()?, na.to_vec()?, nb.to_vec()?);
        let moved = xa.iter().zip(&x0).any(|(a, b)| a != b) && na.iter().all(|v| v.is_finite()) && na.iter().any(|v| *v != 0.0);
        out.push(exact(
            "astral_q4_moe_combine_inject_rms_2048",
            format!("{nt} tokens, top-{k} + shared, {s} streams: bit for bit moe_combine + hc_inject_rms"),
            two && one && moved && bits(&xa, &xb) && bits(&na, &nb),
            Some(format!("{t1:.1} us vs {t0:.1} us (one launch each)")),
        ));
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_IQ_SWQ: `astral_gemm_*_s8_t128s` (gate_up GEMM with SwiGLU + per-32 quantisation in its epilogue) bit for bit
/// `launch_mma` (t128w) then `astral_qw_swiglu_q8`: int8 values and scales of the down GEMM's activations, 2,200 slots over 8
/// experts (no split K), IQ3_S / IQ3_XXS / IQ2_XXS (and, with `set_iq_lb`, IQ2_XS / IQ2_S / IQ1_M) gate_up of 2 x 512 rows over
/// 2048, with timing.
pub(super) fn iq_swq_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    use astral_kernels::qwen::QwenOps;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_iq_s8(true);
    g.set_iq_t128(true);
    g.set_iq_raw(true);
    g.set_iq_lb(true);
    // Fixed-order reduction for the short activation-plane cases below. The timed grid never splits.
    g.reserve_split_workspace(ctx, 2 * 17 * 8 * 1024)?;
    let qw = QwenOps::new(&reg)?;
    let q4 = astral_kernels::qwen4::Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x5A9);
    let (mats, inter, k, slots) = (8usize, 512usize, 2048usize, 2200usize);
    for ty in [GemvType::Iq3S, GemvType::Iq3Xxs, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq1M, GemvType::Iq4Xs, GemvType::Q4K] {
        g.set_iq_w8(true);
        let ids: Vec<i32> = (0..slots).map(|_| (rng.next_u64() % mats as u64) as i32).collect();
        let raw = random_ggml(&mut rng, ty, mats, 2 * inter, k);
        let m = GemvMatrix::upload(ctx, ty, (2 * inter) as u32, k as u32, mats as u32, &raw, &[], None)?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(slots * k, 1.0))?;
        let dids = DeviceBuffer::from_slice(ctx, &ids)?;
        let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, slots)?, DeviceBuffer::<i32>::zeroed(ctx, mats + 1)?);
        let max_items = mats + slots.div_ceil(128);
        let (mut items, mut idx) = (DeviceBuffer::<u32>::zeroed(ctx, 3 * max_items)?, DeviceBuffer::<u32>::zeroed(ctx, slots)?);
        let mut qx = QAct::with_f16(ctx, k as u32, slots as u32)?;
        g.sort_slots(&stream, &dids, mats as u32, &mut order, &mut start)?;
        let ni = g.moe_mma_items_tok(&stream, &order, &start, slots as u32, mats as u32, &mut items, &mut idx, 128)?;
        g.quantize(&stream, &dx, k as u32, slots as u32, &mut qx)?;
        let mut gu = DeviceBuffer::<f32>::zeroed(ctx, slots * 2 * inter)?;
        let (mut qa, mut qb) = (QAct::with_f16(ctx, inter as u32, slots as u32)?, QAct::with_f16(ctx, inter as u32, slots as u32)?);
        let ev: Vec<Event> = (0..3).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
        ev[0].record(&stream)?;
        for _ in 0..10 {
            g.launch_mma(&stream, &m, &qx, slots as u32, &mut gu, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
            qw.swiglu_q8(&stream, &gu, 2 * inter, &mut qa, slots as u32)?;
        }
        ev[1].record(&stream)?;
        let mut fused = true;
        for _ in 0..10 {
            fused &= g.launch_mma_swq(&stream, &m, &qx, slots as u32, &mut qb, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
        }
        ev[2].record(&stream)?;
        stream.synchronize()?;
        let (t0, t1) = (f64::from(ev[0].elapsed_ms(&ev[1])?) * 100.0, f64::from(ev[1].elapsed_ms(&ev[2])?) * 100.0);
        let ((aq, ad), (bq, bd)) = (qa.to_host()?, qb.to_host()?);
        let n = slots * inter;
        let same_q = aq[..n] == bq[..n];
        let same_d = ad[..n / 32].iter().zip(&bd[..n / 32]).all(|(x, y)| x.to_bits() == y.to_bits());
        // Most SwiGLU values quantise to small integers (heavy tails): the check is that most groups carry a scale.
        let nz = bd[..n / 32].iter().filter(|v| **v != 0.0).count() > n / 64 && bq[..n].iter().any(|v| *v != 0);
        out.push(exact(
            "astral_gemm_iq_s8_t128s",
            format!("{ty:?} gate_up 2 x {inter} x {k}, {slots} slots: SwiGLU-quantised epilogue bit for bit launch_mma + swiglu_q8"),
            fused && same_q && same_d && nz,
            Some(format!("fused {fused}, int8 {same_q}, scales {same_d}; {t1:.1} us vs {t0:.1} us")),
        ));
        iq_plane_cases(ctx, out, &mut g, &stream, &qw, &q4, &m)?;
    }
    Ok(())
}

/// Compare the complete active rows (these fixtures allocate exactly that many), including any retained f16 copy.
fn iq_plane_difference(a: &QAct, b: &QAct, rows: u32, keep_h: bool) -> Result<Option<String>> {
    if a.slots != rows || b.slots != rows || !a.has_f16() || b.has_f16() != keep_h {
        return Ok(Some(format!("slots {}/{}, f16 {}/{}", a.slots, b.slots, a.has_f16(), b.has_f16())));
    }
    let ((aq, ad), (bq, bd)) = (a.to_host()?, b.to_host()?);
    let k = a.k as usize;
    if let Some(i) = aq.iter().zip(&bq).position(|(x, y)| x != y) {
        return Ok(Some(format!("q row {} col {}", i / k, i % k)));
    }
    if let Some(i) = ad.iter().zip(&bd).position(|(x, y)| x.to_bits() != y.to_bits()) {
        return Ok(Some(format!("d row {} group {}", i / (k / 32), i % (k / 32))));
    }
    if keep_h && a.f16_to_host()? != b.f16_to_host()? {
        return Ok(Some("f16".into()));
    }
    Ok(None)
}

/// P1 norep: compare each producer to itself with either or both f16 copies omitted. Each run shares the exact same
/// weights, token rows, route permutation and work items. Only the activation allocations change.
fn iq_plane_cases(
    ctx: &Arc<Context>,
    out: &mut Vec<CaseResult>,
    g: &mut Gemv,
    stream: &Stream,
    qw: &astral_kernels::qwen::QwenOps,
    q4: &astral_kernels::qwen4::Qwen4Ops,
    gate: &GemvMatrix,
) -> Result<()> {
    let (ty, h, inter) = (gate.ty, gate.k as usize, gate.n as usize / 2);
    let mut rng = Rng::new(0x5A91);
    let raw = random_ggml(&mut rng, ty, gate.n_mats as usize, h, inter);
    let down = GemvMatrix::upload(ctx, ty, h as u32, inter as u32, gate.n_mats, &raw, &[], None)?;
    let tok = g.iq_s8_tok(gate);
    if !g.iq_s8_eligible(gate) || !g.iq_s8_eligible(&down) || tok != 128 || g.iq_s8_tok(&down) != tok {
        return Err(AstralError::Invalid(format!("{ty:?}: expected IQ S8 T128 for both projections")));
    }
    let split_k = astral_core::settings::var_os("ASTRAL_NO_SPLITK").is_none();
    // 17 x 8: 10 items, 2 gate splits. 9 x 4: first four experts, 5 items, 4 gate and 2 down splits.
    // Disable W8 on the first grid so the fusion probe declines even if split K is disabled globally.
    for (path, nt, top, w8, swq8) in [("swiglu_q8", 17usize, 8usize, false, true), ("swiglu + quantize", 9, 4, true, false), ("fused", 256, 8, true, true)] {
        g.set_iq_w8(w8);
        let slots = nt * top;
        let (t, sl) = (nt as u32, slots as u32);
        let mut x = rng.vec_f32(nt * h, 1.0);
        // A zero group and exact half-integer rounding boundaries at scale 1/128.
        x[..64].fill(0.0);
        x[32..38].copy_from_slice(&[127.0 / 128.0, -127.0 / 128.0, 0.5 / 128.0, -0.5 / 128.0, 1.5 / 128.0, -1.5 / 128.0]);
        let dx = DeviceBuffer::from_slice(ctx, &x)?;
        let ids: Vec<i32> = (0..slots).map(|s| ((s + s / top) % top) as i32).collect();
        let dids = DeviceBuffer::from_slice(ctx, &ids)?;
        let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, slots)?, DeviceBuffer::<i32>::zeroed(ctx, top + 1)?);
        let mut items = DeviceBuffer::<u32>::zeroed(ctx, 3 * (top + slots.div_ceil(tok as usize)))?;
        let (mut idx, mut xtok) = (DeviceBuffer::<u32>::zeroed(ctx, slots)?, DeviceBuffer::<u32>::zeroed(ctx, slots)?);
        g.sort_slots(stream, &dids, top as u32, &mut order, &mut start)?;
        let ni = g.moe_mma_items_tok(stream, &order, &start, sl, top as u32, &mut items, &mut idx, tok)?;
        q4.div_u32(stream, &idx, &mut xtok, top as u32, sl)?;
        let run = |hx: bool, ha: bool| -> Result<(QAct, QAct, Vec<f32>)> {
            let alloc = |width, rows, keep| if keep { QAct::with_f16(ctx, width, rows) } else { QAct::new(ctx, width, rows) };
            let (mut qx, mut qa) = (alloc(gate.k, t, hx)?, alloc(down.k, sl, ha)?);
            g.quantize(stream, &dx, gate.k, t, &mut qx)?;
            let fused = swq8 && g.launch_mma_swq(stream, gate, &qx, t, &mut qa, sl, &items, ni, &xtok, &idx, sl)?;
            if fused != (swq8 && w8) {
                return Err(AstralError::Invalid(format!("{ty:?} {path} qx.h={hx} qa.h={ha}: unexpected fusion result {fused}")));
            }
            if !fused {
                let mut gu = DeviceBuffer::<f32>::zeroed(ctx, slots * 2 * inter)?;
                g.launch_mma(stream, gate, &qx, t, &mut gu, sl, &items, ni, &xtok, &idx, sl)?;
                if swq8 {
                    qw.swiglu_q8(stream, &gu, 2 * inter, &mut qa, sl)?;
                } else {
                    let mut act = DeviceBuffer::<f32>::zeroed(ctx, slots * inter)?;
                    q4.swiglu(stream, &gu, 2 * inter, down.k, &mut act, sl)?;
                    g.quantize(stream, &act, down.k, sl, &mut qa)?;
                }
            }
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, slots * h)?;
            g.launch_mma(stream, &down, &qa, sl, &mut y, sl, &items, ni, &idx, &idx, sl)?;
            stream.synchronize()?;
            Ok((qx, qa, y.to_vec()?))
        };
        let (x0, a0, y0) = run(true, true)?;
        let routed = idx.to_vec()?.iter().zip(xtok.to_vec()?).all(|(&i, token)| i < sl && token == i / top as u32);
        let valid = y0.iter().all(|v| v.is_finite()) && y0.chunks_exact(h).all(|row| row.iter().any(|v| *v != 0.0));
        for (hx, ha) in [(true, false), (false, false), (false, true)] {
            let (qx, qa, y) = run(hx, ha)?;
            let xd = iq_plane_difference(&x0, &qx, t, hx)?;
            let ad = iq_plane_difference(&a0, &qa, sl, ha)?;
            let yd = y0.iter().zip(&y).position(|(a, b)| a.to_bits() != b.to_bits()).map(|i| (i / h, i % h));
            out.push(exact(
                "IQ S8 planes",
                format!("{ty:?} {path}, {nt} x {top}, {ni} items, qx.h={hx} qa.h={ha} vs both f16 copies"),
                routed && valid && xd.is_none() && ad.is_none() && yd.is_none(),
                Some(format!("split K enabled {split_k}, route {routed}, valid down {valid}, first differences qx {xd:?}, qa {ad:?}, down {yd:?}")),
            ));
        }
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_BF16_M: `astral_gemm_bf16_f16_m` (64 x 64 tiles) bit for bit against `astral_gemm_bf16_f16_l` (128 x 128) through
/// [`Gemv::launch_tf32`], on small grids (where _m is taken) with partial tiles in both dimensions.
pub(super) fn bf16_m_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let (mut gl, mut gm) = (Gemv::new(&reg)?, Gemv::new(&reg)?);
    gl.set_bf16_l(true, false);
    gm.set_bf16_l(true, true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x4B16);
    for &(n, k, nt, scaled) in &[(320usize, 2048usize, 600usize, false), (256, 4096, 305, true), (32, 2048, 2048, false), (100, 512, 77, false)] {
        let raw: Vec<u8> = rng.vec_f32(n * k, 0.25).iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let sc = [1.375f32];
        let m = GemvMatrix::upload(ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], scaled.then_some(&sc[..]))?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 1.0))?;
        let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, nt * n)?, DeviceBuffer::<f32>::zeroed(ctx, nt * n)?);
        gl.launch_tf32(&stream, &m, &dx, k as u32, &mut y0, nt as u32)?;
        gm.launch_tf32(&stream, &m, &dx, k as u32, &mut y1, nt as u32)?;
        stream.synchronize()?;
        let (a, b) = (y0.to_vec()?, y1.to_vec()?);
        let same = a.iter().zip(&b).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
        let nz = b.iter().filter(|v| **v != 0.0).count();
        out.push(exact(
            "astral_gemm_bf16_f16_m",
            format!("BF16 n{n} k{k} t{nt} scale {scaled}: bit-identical to astral_gemm_bf16_f16_l"),
            same == a.len() && nz > a.len() / 2,
            Some(format!("{same} of {} equal, {nz} nonzero", a.len())),
        ));
    }
    Ok(())
}

/// Q4-21: `Gemv::launch_q8_s8_l` (int8 mma, 128 x 128 tiles) against `Gemv::launch_mma` on int8 activations (no f16 plane: the
/// P0 int8 kernel) bit for bit: whole and partial 128-row and 128-token tiles (n 1088 = 8 x 128 + 64, 305 = 2 x 128 + 49 tokens),
/// and one case with a matrix scale.
pub(super) fn q8_s8_l_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::{MmaWork, QAct};
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x4218);
    for &(n, k, nt, scaled) in &[(2048usize, 2048usize, 600usize, false), (1088, 4096, 305, true), (1024, 512, 256, false), (4096, 2048, 2048, false), (12288, 2048, 4096, false)] {
        let raw = random_ggml(&mut rng, GemvType::Q8_0, 1, n, k);
        let (qs, aux) = astral_quant::repack_q8_0(&raw)?;
        let sc = [1.375f32];
        let m = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &aux, scaled.then_some(&sc[..]))?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 1.0))?;
        let mut qa = QAct::new(ctx, k as u32, nt as u32)?;
        g.quantize(&stream, &dx, k as u32, nt as u32, &mut qa)?;
        let rows: Vec<(u32, u32)> = (0..nt as u32).map(|t| (t, t)).collect();
        let mut w = MmaWork::default();
        w.push(0, &rows);
        let (items, xidx, yidx) = (DeviceBuffer::from_slice(ctx, &w.items)?, DeviceBuffer::from_slice(ctx, &w.xidx)?, DeviceBuffer::from_slice(ctx, &w.yidx)?);
        let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, nt * n)?, DeviceBuffer::<f32>::zeroed(ctx, nt * n)?);
        g.launch_mma(&stream, &m, &qa, nt as u32, &mut y0, nt as u32, &items, w.n_items(), &xidx, &yidx, w.xidx.len() as u32)?;
        g.launch_q8_s8_l(&stream, &m, &qa, nt as u32, &mut y1)?;
        stream.synchronize()?;
        let (a, b) = (y0.to_vec()?, y1.to_vec()?);
        let same = a.iter().zip(&b).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
        let nz = b.iter().filter(|v| **v != 0.0).count();
        out.push(exact(
            "astral_gemm_q8_0_s8_l",
            format!("Q8_0 n{n} k{k} t{nt} scale {scaled}: bit-identical to the int8 mma (P0)"),
            same == a.len() && nz > a.len() / 2,
            Some(format!("{same} of {} equal, {nz} nonzero", a.len())),
        ));
        // GPU time of 10 launches each.
        let time = |g: &Gemv, y: &mut DeviceBuffer<f32>| -> Result<f64> {
            let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
            e0.record(&stream)?;
            for _ in 0..10 {
                g.launch_q8_s8_l(&stream, &m, &qa, nt as u32, y)?;
            }
            e1.record(&stream)?;
            stream.synchronize()?;
            Ok(f64::from(e0.elapsed_ms(&e1)?) * 100.0)
        };
        let t1 = time(&g, &mut y1)?;
        // Q4-21 ASTRAL_Q4_S8_SC: the scales of eight stages per read, bit for bit astral_gemm_q8_0_s8_l.
        g.set_s8_sc(true);
        let mut y3 = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
        g.launch_q8_s8_l(&stream, &m, &qa, nt as u32, &mut y3)?;
        stream.synchronize()?;
        let c3 = y3.to_vec()?;
        let same3 = c3.iter().zip(&b).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
        let tc = time(&g, &mut y3)?;
        g.set_s8_sc(false);
        out.push(exact(
            "astral_gemm_q8_0_s8_lc",
            format!("Q8_0 n{n} k{k} t{nt} scale {scaled}: bit-identical to astral_gemm_q8_0_s8_l"),
            same3 == b.len(),
            Some(format!("{same3} of {} equal; {tc:.1} us vs {t1:.1} us", b.len())),
        ));
        // Q4-21 ASTRAL_Q4_S8_LW (64- / 128-byte row runs per stage), K % 256: bit for bit
        // astral_gemm_q8_0_s8_l.
        for lw in [1u8, 2, 4, 6].into_iter().filter(|_| k % 256 == 0) {
            g.set_s8_lw(lw);
            let mut y4 = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
            g.launch_q8_s8_l(&stream, &m, &qa, nt as u32, &mut y4)?;
            stream.synchronize()?;
            let c4 = y4.to_vec()?;
            let same4 = c4.iter().zip(&b).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
            let tw = time(&g, &mut y4)?;
            g.set_s8_lw(0);
            out.push(exact(
                match lw {
                    1 => "astral_gemm_q8_0_s8_lw",
                    2 => "astral_gemm_q8_0_s8_lw2",
                    4 => "astral_gemm_q8_0_s8_lw4",
                    _ => "astral_gemm_q8_0_s8_lwn",
                },
                format!("Q8_0 n{n} k{k} t{nt} scale {scaled}: bit-identical to astral_gemm_q8_0_s8_l"),
                same4 == b.len(),
                Some(format!("{same4} of {} equal; {tw:.1} us vs lc {tc:.1} us vs {t1:.1} us", b.len())),
            ));
        }
    }
    Ok(())
}

/// K22-E: `Gemv::launch_q8_mma4` (128 x 128 tile) against `Gemv::launch_mma` (mma3) bit for bit, on
/// shapes where mma3 does not split K ((n / 64) x 64-token items >= 256, so `q8_mma4_exact` holds):
/// full and partial 128-token items (600 = 4 x 128 + 88, 305 = 2 x 128 + 49 tokens) and a permuted
/// output row map, so a wrong token or row index shows.
pub(super) fn q8_mma4_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::{MmaWork, QAct};
    let reg = KernelRegistry::load(ctx)?;
    let g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x22E);
    for &(n, k, nt) in &[(2048usize, 256usize, 600usize), (4096, 128, 305)] {
        let raw = random_ggml(&mut rng, GemvType::Q8_0, 1, n, k);
        let (qs, aux) = astral_quant::repack_q8_0(&raw)?;
        let m = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &aux, None)?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 1.0))?;
        let mut qa = QAct::with_f16(ctx, k as u32, nt as u32)?;
        g.quantize(&stream, &dx, k as u32, nt as u32, &mut qa)?;
        // gcd(7, nt) == 1: a permutation of the output rows.
        let rows: Vec<(u32, u32)> = (0..nt as u32).map(|t| (t, (t * 7 + 3) % nt as u32)).collect();
        let run = |chunk: usize| -> Result<Vec<f32>> {
            let mut w = MmaWork::default();
            w.push_chunked(0, &rows, chunk);
            let (items, xidx, yidx) = (DeviceBuffer::from_slice(ctx, &w.items)?, DeviceBuffer::from_slice(ctx, &w.xidx)?, DeviceBuffer::from_slice(ctx, &w.yidx)?);
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
            let (ni, il) = (w.n_items(), w.xidx.len() as u32);
            if chunk == 128 {
                g.launch_q8_mma4(&stream, &m, &qa, nt as u32, &mut y, nt as u32, &items, ni, &xidx, &yidx, il)?;
            } else {
                g.launch_mma(&stream, &m, &qa, nt as u32, &mut y, nt as u32, &items, ni, &xidx, &yidx, il)?;
            }
            stream.synchronize()?;
            y.to_vec()
        };
        let (y3, y4) = (run(64)?, run(128)?);
        let same = y3.iter().zip(&y4).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let nz = y4.iter().filter(|v| **v != 0.0).count();
        let exact_shape = g.q8_mma4_exact(&m, &qa, nt.div_ceil(64) as u32);
        out.push(exact(
            "gemm_q8_0_mma4",
            format!("Q8_0 n{n} k{k} t{nt}: bit-identical to mma3"),
            exact_shape && same == y3.len() && nz == y4.len(),
            Some(format!("{same} of {} equal, {nz} nonzero, exact shape {exact_shape}", y3.len())),
        ));
    }
    Ok(())
}

/// K22-N2: the f16-accumulating mma4 kernels (`Gemv::set_f16acc`) against the f32-accumulating ones on the
/// same inputs, Q8_0 (`launch_q8_mma4`) and NVFP4 (`launch_mma4`), k = 2304 (36 stages), whole and partial
/// 128-token items and permuted output rows. Lossy by design: the RMS of the difference must stay within
/// 2e-3 of the RMS of the f32 outputs and the largest difference within 2e-2 of it (f16 accumulation per
/// 64-wide stage gives about 3e-4; a wrong fragment, token or row gives order 1), every output finite.
pub(super) fn f16acc_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::{MmaWork, QAct};
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x22F2);
    for &(ty, n, k, nt) in &[(GemvType::Q8_0, 2048usize, 2304usize, 600usize), (GemvType::Nvfp4, 2304, 2304, 305)] {
        let raw = random_ggml(&mut rng, ty, 1, n, k);
        let (qs, aux) = if ty == GemvType::Q8_0 { astral_quant::repack_q8_0(&raw)? } else { astral_quant::repack_nvfp4(&raw)? };
        let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, 1, &qs, &aux, None)?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 1.0))?;
        let mut qa = QAct::with_f16(ctx, k as u32, nt as u32)?;
        g.quantize(&stream, &dx, k as u32, nt as u32, &mut qa)?;
        // gcd(7, nt) == 1: a permutation of the output rows.
        let rows: Vec<(u32, u32)> = (0..nt as u32).map(|t| (t, (t * 7 + 3) % nt as u32)).collect();
        let mut w = MmaWork::default();
        w.push_chunked(0, &rows, 128);
        let (items, xidx, yidx) = (DeviceBuffer::from_slice(ctx, &w.items)?, DeviceBuffer::from_slice(ctx, &w.xidx)?, DeviceBuffer::from_slice(ctx, &w.yidx)?);
        let (ni, il) = (w.n_items(), w.xidx.len() as u32);
        let mut run = |h: bool| -> Result<Vec<f32>> {
            g.set_f16acc(h);
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
            if ty == GemvType::Q8_0 {
                g.launch_q8_mma4(&stream, &m, &qa, nt as u32, &mut y, nt as u32, &items, ni, &xidx, &yidx, il)?;
            } else {
                g.launch_mma4(&stream, &m, &qa, nt as u32, &mut y, nt as u32, &items, ni, &xidx, &yidx, il)?;
            }
            stream.synchronize()?;
            y.to_vec()
        };
        let (yf, yh) = (run(false)?, run(true)?);
        g.set_f16acc(false);
        let rms = (yf.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / yf.len() as f64).sqrt();
        let mut error = ErrorStats { max_abs: 0.0, max_scaled: 0.0, worst_index: 0 };
        let mut ss = 0.0f64;
        for (i, (a, b)) in yf.iter().zip(&yh).enumerate() {
            let d = (f64::from(*a) - f64::from(*b)).abs();
            ss += d * d;
            if d > error.max_abs {
                error = ErrorStats { max_abs: d, max_scaled: d / rms, worst_index: i };
            }
        }
        let rel = (ss / yf.len() as f64).sqrt() / rms;
        let finite = yh.iter().all(|v| v.is_finite());
        out.push(CaseResult {
            kernel: "gemm_mma4 f16 accumulation",
            case: format!("{ty:?} n{n} k{k} t{nt}: vs f32 accumulation"),
            error,
            tolerance: 2e-2,
            pass: finite && rms > 0.0 && rel <= 2e-3 && error.max_scaled <= 2e-2,
            info: Some(format!("rms of the difference / rms {rel:.2e}, largest / rms {:.2e}, finite {finite}", error.max_scaled)),
        });
    }
    Ok(())
}

/// Random MXFP4 blocks with scales near 1 (E8M0 120..=134) so outputs stay well scaled.
fn random_mxfp4(rng: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut v = vec![0u8; n_blocks * 17];
    for b in v.chunks_mut(17) {
        b[0] = 120 + (rng.next_u64() % 15) as u8;
        for q in &mut b[1..] {
            *q = rng.next_u64() as u8;
        }
    }
    v
}

/// Exercise Qwen3.5's two weight planes independently. Only the low-exponent
/// blocks contribute, so a large exact block cannot hide a wrong nibble.
fn mx_reencoded_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::{MmaWork, QAct};
    let reg = KernelRegistry::load(ctx)?;
    let g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let (n, k, nt) = (128usize, 1024usize, 128usize);
    let packed = vec![0x33; n * k / 2];
    let scales: Vec<u8> = [127, 109].into_iter().cycle().take(n * k / 32).collect();
    let nv = astral_quant::mxfp4_ct_to_nvfp4(&packed, &scales, n, k)?;
    let mx = astral_quant::mxfp4_ct_reorder(&packed, n, k)?;
    let mut m = GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, 1, &nv.qs, &nv.aux, Some(&[nv.mat_scale]))?;
    m.add_frag(ctx, &nv.qs, &nv.aux)?;
    m.mx_scale = Some(DeviceBuffer::from_slice(ctx, &scales)?);
    let before = m.bytes();
    m.mx_values = Some(DeviceBuffer::from_slice(ctx, &mx)?);
    let extra = m.bytes() - before;
    let native = 1.5 * 2f32.powi(-18) * (k / 2) as f32;
    let converted = astral_quant::e2m1_value(nv.qs[16] & 15) * astral_quant::e4m3fn_value(nv.aux[2]) * nv.mat_scale * (k / 2) as f32;
    out.push(exact(
        "mx_reencoded",
        "planes".into(),
        extra == n * k / 2 && nv.reencoded_blocks == n * k / 64 && native != converted && converted > 0.0,
        Some(format!("extra device bytes {extra}, native {native}, converted {converted}")),
    ));
    let x: Vec<f32> = (0..nt * k).map(|i| if i % 64 < 32 { 0.0 } else { 1.0 }).collect();
    let dx = DeviceBuffer::from_slice(ctx, &x)?;
    let rows: Vec<_> = (0..nt as u32).map(|r| (r, r)).collect();
    for (path, chunk) in [("decode", 1), ("ordinary", 64), ("frag", 128)] {
        let t = if chunk == 1 { 1 } else { nt as u32 };
        let mut qa = QAct::with_f16(ctx, k as u32, t)?;
        g.quantize(&stream, &dx, k as u32, t, &mut qa)?;
        let mut y = DeviceBuffer::<f32>::zeroed(ctx, t as usize * n)?;
        if t == 1 {
            g.launch_q(&stream, &m, &qa, &mut y, None)?;
        } else {
            let mut w = MmaWork::default();
            w.push_chunked(0, &rows, chunk);
            let items = DeviceBuffer::from_slice(ctx, &w.items)?;
            let idx = DeviceBuffer::from_slice(ctx, &w.xidx)?;
            if chunk == 64 {
                g.launch_mma(&stream, &m, &qa, t, &mut y, t, &items, w.n_items(), &idx, &idx, t)?;
            } else {
                g.launch_mma5(&stream, &m, &qa, t, &mut y, t, &items, w.n_items(), &idx, &idx, t)?;
            }
            stream.synchronize()?;
        }
        stream.synchronize()?;
        let want = if t == 1 && astral_core::settings::var_os("ASTRAL_MX_VIA_NVFP4").is_none() { native } else { converted };
        let got = y.to_vec()?;
        let pass = got.iter().all(|v| (*v - want).abs() <= want * 1e-4);
        out.push(exact("mx_reencoded", path.into(), pass, Some(format!("first {}, expected {want}", got[0]))));
    }
    Ok(())
}

/// MXFP4 GEMV vs the f64 reference, then effective weight bandwidth on a matrix larger than L2.
pub(super) fn mxfp4_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    mx_reencoded_cases(ctx, out)?;
    let reg = KernelRegistry::load(ctx)?;
    let gemv = GemvMxfp4F32::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x3F4);
    // Inkling: hidden 2304, expert 1152; Qwen3.8-27B: hidden 5120, FFN 17408.
    let shapes: &[(usize, usize)] = &[(2304, 2304), (2304, 1152), (1152, 2304), (5120, 17408), (8, 64)];
    for &(n, k) in shapes {
        let blocks = random_mxfp4(&mut rng, n * k / 32);
        let (qs, es) = astral_quant::repack_mxfp4(&blocks)?;
        let dqs = DeviceBuffer::from_slice(ctx, &qs)?;
        let des = DeviceBuffer::from_slice(ctx, &es)?;
        for b in [1usize, 2, 4] {
            let x = rng.vec_f32(b * k, 1.0);
            let (want, l1) = reference::gemv_mxfp4(&blocks, &x, n, k, b);
            let dx = DeviceBuffer::from_slice(ctx, &x)?;
            let mut dy = DeviceBuffer::<f32>::zeroed(ctx, b * n)?;
            gemv.launch(&stream, &dqs, &des, &dx, &mut dy, n as u32, k as u32, b as u32)?;
            stream.synchronize()?;
            // Error relative to sum|w*x|: any f32 summation order stays within ~(depth * eps)
            // of the exact result in this metric. 4e-6 is ~32 ulp, far below model-level effects.
            let tol = 4e-6;
            let got = dy.to_vec()?;
            let mut error = ErrorStats { max_abs: 0.0, max_scaled: 0.0, worst_index: 0 };
            for (i, ((&g, &w), &a)) in got.iter().zip(&want).zip(&l1).enumerate() {
                let d = (g as f64 - w as f64).abs();
                let sc = if g.is_finite() { d / a.max(1e-30) } else { f64::INFINITY };
                if sc > error.max_scaled {
                    error = ErrorStats { max_abs: d, max_scaled: sc, worst_index: i };
                }
            }
            out.push(CaseResult { kernel: "astral_gemv_mxfp4_f32", case: format!("n{n} k{k} b{b}"), error, tolerance: tol, pass: error.max_scaled <= tol, info: None });
        }
    }

    // Bandwidth: 16384 x 8192 MXFP4 = 71.3 MB of weights + scales (> 50 MB L2).
    let (n, k) = (16384usize, 8192usize);
    let blocks = random_mxfp4(&mut rng, n * k / 32);
    let (qs, es) = astral_quant::repack_mxfp4(&blocks)?;
    let dqs = DeviceBuffer::from_slice(ctx, &qs)?;
    let des = DeviceBuffer::from_slice(ctx, &es)?;
    let weight_bytes = (qs.len() + es.len()) as f64;
    let mut info = Vec::new();
    for b in [1usize, 4] {
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(b * k, 1.0))?;
        let mut dy = DeviceBuffer::<f32>::zeroed(ctx, b * n)?;
        let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
        let warm = Instant::now();
        while warm.elapsed().as_millis() < 300 {
            gemv.launch(&stream, &dqs, &des, &dx, &mut dy, n as u32, k as u32, b as u32)?;
            stream.synchronize()?;
        }
        let iters = 50;
        e0.record(&stream)?;
        for _ in 0..iters {
            gemv.launch(&stream, &dqs, &des, &dx, &mut dy, n as u32, k as u32, b as u32)?;
        }
        e1.record(&stream)?;
        e1.synchronize()?;
        let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
        info.push(format!("b{b}: {us:.1} us, {:.0} GB/s of weights", weight_bytes / (us * 1e-6) / 1e9));
    }
    out.push(exact("perf: mxfp4 gemv 16384x8192", "timing".into(), true, Some(info.join("; "))));
    Ok(())
}

pub(super) fn err_vs_l1(got: &[f32], want: &[f32], l1: &[f64]) -> ErrorStats {
    let mut e = ErrorStats { max_abs: 0.0, max_scaled: 0.0, worst_index: 0 };
    for (i, ((&g, &w), &a)) in got.iter().zip(want).zip(l1).enumerate() {
        let d = (g as f64 - w as f64).abs();
        let sc = if g.is_finite() { d / a.max(1e-30) } else { f64::INFINITY };
        if sc > e.max_scaled {
            e = ErrorStats { max_abs: d, max_scaled: sc, worst_index: i };
        }
    }
    e
}

/// Tensor-core MXFP4 kernel vs the f64 reference on f16-rounded activations (its contract),
/// then timing on the same 16384 x 8192 matrix as the CUDA-core kernel, batches 1..8.
pub(super) fn mxfp4_mma_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mma = GemmMxfp4MmaF32::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x3F5);
    let shapes: &[(usize, usize)] = &[(2304, 2304), (2304, 1152), (1152, 2304), (5120, 17408), (16, 64), (48, 4160)];
    for &(n, k) in shapes {
        let blocks = random_mxfp4(&mut rng, n * k / 32);
        let (q, sc) = astral_quant::repack_mxfp4_mma(&blocks, n, k)?;
        let (dq, ds) = (DeviceBuffer::from_slice(ctx, &q)?, DeviceBuffer::from_slice(ctx, &sc)?);
        for b in [1usize, 3, 8] {
            let x = rng.vec_f32(b * k, 1.0);
            let xh: Vec<f32> = x.iter().map(|&v| astral_quant::round_through_f16(v)).collect();
            let (want, l1) = reference::gemv_mxfp4(&blocks, &xh, n, k, b);
            let dx = DeviceBuffer::from_slice(ctx, &x)?;
            let mut dy = DeviceBuffer::<f32>::zeroed(ctx, b * n)?;
            mma.launch(&stream, &dq, &ds, &dx, &mut dy, n as u32, k as u32, b as u32)?;
            stream.synchronize()?;
            let error = err_vs_l1(&dy.to_vec()?, &want, &l1);
            out.push(CaseResult { kernel: "astral_gemm_mxfp4_mma_f32", case: format!("n{n} k{k} b{b}"), error, tolerance: 4e-6, pass: error.max_scaled <= 4e-6, info: None });
            // Same inputs given as f16 bit patterns must give the same result.
            let xbits: Vec<u16> = x.iter().map(|&v| astral_quant::f32_to_f16(v)).collect();
            let dxh = DeviceBuffer::from_slice(ctx, &xbits)?;
            let mut dyh = DeviceBuffer::<f32>::zeroed(ctx, b * n)?;
            mma.launch_f16(&stream, &dq, &ds, &dxh, &mut dyh, n as u32, k as u32, b as u32)?;
            stream.synchronize()?;
            let error = err_vs_l1(&dyh.to_vec()?, &want, &l1);
            out.push(CaseResult { kernel: "astral_gemm_mxfp4_mma_f16x", case: format!("n{n} k{k} b{b}"), error, tolerance: 4e-6, pass: error.max_scaled <= 4e-6, info: None });
        }
    }
    for &(n, k) in &[(16384usize, 8192usize), (5120, 17408), (2304, 2304)] {
        let blocks = random_mxfp4(&mut rng, n * k / 32);
        let (q, sc) = astral_quant::repack_mxfp4_mma(&blocks, n, k)?;
        let bytes = (q.len() + sc.len()) as f64;
        let (dq, ds) = (DeviceBuffer::from_slice(ctx, &q)?, DeviceBuffer::from_slice(ctx, &sc)?);
        let mut info = Vec::new();
        for b in [1usize, 2, 4, 8] {
            let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(b * k, 1.0))?;
            let mut dy = DeviceBuffer::<f32>::zeroed(ctx, b * n)?;
            let warm = Instant::now();
            while warm.elapsed().as_millis() < 300 {
                mma.launch(&stream, &dq, &ds, &dx, &mut dy, n as u32, k as u32, b as u32)?;
                stream.synchronize()?;
            }
            let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
            e0.record(&stream)?;
            for _ in 0..50 {
                mma.launch(&stream, &dq, &ds, &dx, &mut dy, n as u32, k as u32, b as u32)?;
            }
            e1.record(&stream)?;
            e1.synchronize()?;
            let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / 50.0;
            info.push(format!("b{b}: {us:.1} us {:.0} GB/s", bytes / (us * 1e-6) / 1e9));
        }
        out.push(exact("perf: mxfp4 mma", format!("{n}x{k}"), true, Some(info.join("; "))));
    }
    Ok(())
}

/// Q4-10a: a launch-invariant [`Gemv`] gives each of 128 tokens the same output bits in one launch of 128 as in
/// 128 launches of one, on a BF16 matrix short enough (the Qwen4 GDN a / b projection) for the block-per-row
/// kernel at one token. The default Gemv runs the same work for the info line: its differing outputs show that
/// the comparison can see the kernel switch.
pub(super) fn gemv_launch_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x410A);
    let (n, k, nt) = (64usize, 2048usize, 128usize);
    let raw = random_ggml(&mut rng, GemvType::Bf16, 1, n, k);
    let m = GemvMatrix::upload(ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], None)?;
    let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * k, 1.0))?;
    let zeros = DeviceBuffer::from_slice(ctx, &vec![0i32; nt])?;
    let run = |invariant: bool| -> Result<(Vec<f32>, Vec<f32>)> {
        let mut g = Gemv::new(&reg)?;
        g.set_launch_invariant(invariant);
        let mut all = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
        g.launch_ids(&stream, &m, &dx, k as u32, &mut all, &zeros)?;
        let mut one = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
        for t in 0..nt {
            g.launch_ids(&stream, &m, &dx.view(t * k, k)?, k as u32, &mut one.view_mut(t * n, n)?, &zeros.view(0, 1)?)?;
        }
        stream.synchronize()?;
        Ok((all.to_vec()?, one.to_vec()?))
    };
    let differ = |(a, b): &(Vec<f32>, Vec<f32>)| a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
    let (inv, def) = (run(true)?, run(false)?);
    let nonzero = inv.0.iter().filter(|v| **v != 0.0).count();
    let info = Some(format!("{nonzero} of {} outputs nonzero; default kernel choice: {} differ", nt * n, differ(&def)));
    out.push(exact("astral_gemv_bf16 (launch-invariant)", format!("n{n} k{k}: {nt} tokens in one launch vs one per launch, bit for bit"), differ(&inv) == 0 && nonzero > nt * n / 2, info));
    Ok(())
}

/// PW-04: the shared-matrix BF16 kernel (2 / 4 / 8 slots per warp) against the launch-invariant warp-per-row
/// kernel, bit for bit: row counts that are and are not multiples of 8, slot counts that leave a partial last
/// group, with and without a matrix scale. Every case must also leave most outputs nonzero.
pub(super) fn gemv_shared_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x9404);
    let mut base = Gemv::new(&reg)?;
    base.set_launch_invariant(true);
    base.set_shared_rows(1, 0)?;
    let mut shared = Gemv::new(&reg)?;
    shared.set_launch_invariant(true);
    let slot_counts = [2usize, 3, 5, 7, 8, 9, 17, 128];
    for &(n, k) in &[(1000usize, 2048usize), (4096, 1024)] {
        let raw = random_ggml(&mut rng, GemvType::Bf16, 1, n, k);
        for scale in [None, Some(0.75f32)] {
            let m = GemvMatrix::upload(ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], scale.as_ref().map(std::slice::from_ref))?;
            let smax = *slot_counts.iter().max().unwrap_or(&1);
            let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(smax * k, 1.0))?;
            let zeros = DeviceBuffer::from_slice(ctx, &vec![0i32; smax])?;
            for rows in [2u32, 4, 8] {
                shared.set_shared_rows(rows, 0)?;
                let (mut differ, mut nonzero, mut total) = (0usize, 0usize, 0usize);
                for &s in &slot_counts {
                    let mut y0 = DeviceBuffer::<f32>::zeroed(ctx, s * n)?;
                    let mut y1 = DeviceBuffer::<f32>::zeroed(ctx, s * n)?;
                    base.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &zeros.view(0, s)?)?;
                    shared.launch_ids(&stream, &m, &dx, k as u32, &mut y1, &zeros.view(0, s)?)?;
                    stream.synchronize()?;
                    let (a, b) = (y0.to_vec()?, y1.to_vec()?);
                    differ += a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                    nonzero += b.iter().filter(|v| **v != 0.0).count();
                    total += s * n;
                }
                let case = format!("n{n} k{k} B{rows} scale {scale:?}: slots {slot_counts:?} vs warp-per-row, bit for bit");
                out.push(exact("astral_gemv_bf16_x (shared rows)", case, differ == 0 && nonzero > total / 2, Some(format!("{differ} of {total} differ, {nonzero} nonzero"))));
            }
        }
    }
    // Q4-17a2: the Q8_0 shared-matrix kernels against the Q8_0 warp-per-row GEMV, same slot counts.
    for &(n, k) in &[(1000usize, 2048usize), (4096, 1024)] {
        let raw = random_ggml(&mut rng, GemvType::Q8_0, 1, n, k);
        let (qs, aux) = astral_quant::repack_q8_0(&raw)?;
        for scale in [None, Some(0.75f32)] {
            let m = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &aux, scale.as_ref().map(std::slice::from_ref))?;
            let smax = *slot_counts.iter().max().unwrap_or(&1);
            let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(smax * k, 1.0))?;
            let zeros = DeviceBuffer::from_slice(ctx, &vec![0i32; smax])?;
            for rows in [2u32, 4, 8] {
                shared.set_shared_rows(rows, 0)?;
                let (mut differ, mut nonzero, mut total) = (0usize, 0usize, 0usize);
                for &s in &slot_counts {
                    let mut y0 = DeviceBuffer::<f32>::zeroed(ctx, s * n)?;
                    let mut y1 = DeviceBuffer::<f32>::zeroed(ctx, s * n)?;
                    base.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &zeros.view(0, s)?)?;
                    shared.launch_ids(&stream, &m, &dx, k as u32, &mut y1, &zeros.view(0, s)?)?;
                    stream.synchronize()?;
                    let (a, b) = (y0.to_vec()?, y1.to_vec()?);
                    differ += a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                    nonzero += b.iter().filter(|v| **v != 0.0).count();
                    total += s * n;
                }
                let case = format!("n{n} k{k} B{rows} scale {scale:?}: slots {slot_counts:?} vs warp-per-row, bit for bit");
                out.push(exact("astral_gemv_q8_0_x (shared rows)", case, differ == 0 && nonzero > total / 2, Some(format!("{differ} of {total} differ, {nonzero} nonzero"))));
            }
        }
    }
    Ok(())
}

/// K25: the one-row NVFP4 expert kernel (decode) against the 8-row items kernel on the same
/// work: 8 items of one row each on 8 of 8 matrices, at the gate_up shape (one activation row)
/// and the down shape (one row per item). The outputs must be equal bit for bit and nonzero.
pub(super) fn items1_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::{QAct, QItem, QITEM_ROWS};
    let reg = KernelRegistry::load(ctx)?;
    let gemv = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A25);
    let mats = 8usize;
    for &(n, k, x_rows) in &[(2304usize, 2304usize, 1usize), (2304, 1152, 8)] {
        let raw = random_ggml(&mut rng, GemvType::Nvfp4, mats, n, k);
        let (qs, aux) = astral_quant::repack_nvfp4(&raw)?;
        let scales: Vec<f32> = (0..mats).map(|e| 0.5 + 0.25 * e as f32).collect();
        let m = GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, mats as u32, &qs, &aux, Some(&scales))?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(x_rows * k, 1.0))?;
        let mut qa = QAct::new(ctx, k as u32, x_rows as u32)?;
        gemv.quantize(&stream, &dx, k as u32, x_rows as u32, &mut qa)?;
        let order = [5u32, 2, 7, 0, 3, 6, 1, 4];
        let items: Vec<QItem> = (0..mats)
            .map(|j| {
                let (mut xi, mut yi) = ([0u32; QITEM_ROWS], [0u32; QITEM_ROWS]);
                xi[0] = j.min(x_rows - 1) as u32;
                yi[0] = j as u32;
                QItem { e: order[j], n: 1, xi, yi }
            })
            .collect();
        let ditems = DeviceBuffer::from_slice(ctx, &QItem::words(&items))?;
        let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, mats * n)?, DeviceBuffer::<f32>::zeroed(ctx, mats * n)?);
        gemv.launch_items(&stream, &m, &qa, x_rows as u32, &mut y0, mats as u32, &ditems, mats as u32)?;
        gemv.launch_items1(&stream, &m, &qa, x_rows as u32, &mut y1, mats as u32, &ditems, mats as u32)?;
        stream.synchronize()?;
        let (a, b) = (y0.to_vec()?, y1.to_vec()?);
        let same = a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits());
        let nonzero = b.iter().filter(|v| **v != 0.0).count();
        let info = Some(format!("{nonzero} of {} outputs nonzero", b.len()));
        out.push(exact("astral_gemm_nvfp4_items1", format!("n{n} k{k} x_rows{x_rows}: vs items, bit for bit"), same && nonzero > b.len() / 2, info));
    }
    Ok(())
}

/// Deterministic split-K (prefill GEMMs). The grouped tensor-core GEMM reads the f16 activation
/// plane, so each shape first checks that the inputs reach it: the output is nonzero, matches a
/// CPU reference on the operands as the kernel rounds them, and a change to one activation moves
/// only its token's outputs; an unwritten (all-zero) f16 plane must fail those checks. Then the
/// split workspace runs twice (bit-identical) and against the atomic-add path. Last, the prefill
/// loop-controller projection (`ctrl_t`) runs twice (bit-identical).
pub(super) fn split_k_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::inkling::{InklingOps, CTRL_T_SPLITS};
    use astral_kernels::ops::{MmaWork, QAct};
    let reg = KernelRegistry::load(ctx)?;
    let atomic = Gemv::new(&reg)?;
    let mut det = Gemv::new(&reg)?;
    det.reserve_split_workspace(ctx, 1 << 20)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x5B1);
    // (type, n, k, matrices, tokens): attention output and expert down at a short prompt.
    let cases: &[(GemvType, usize, usize, usize, usize)] = &[(GemvType::Q8_0, 2304, 3072, 1, 5), (GemvType::Nvfp4, 2304, 1152, 3, 6)];
    for &(ty, n, k, mats, nt) in cases {
        let raw = random_ggml(&mut rng, ty, mats, n, k);
        let (qs, aux, gt) = match ty {
            GemvType::Q8_0 => {
                let (q, a) = astral_quant::repack_q8_0(&raw)?;
                (q, a, astral_quant::GgmlType::Q8_0)
            }
            _ => {
                let (q, a) = astral_quant::repack_nvfp4(&raw)?;
                (q, a, astral_quant::GgmlType::Nvfp4)
            }
        };
        let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, mats as u32, &qs, &aux, None)?;
        // Signed activations whose magnitude changes by 100x across 32-value blocks.
        let mut x = rng.vec_f32(nt * k, 1.0);
        for (i, v) in x.iter_mut().enumerate() {
            *v *= [0.03f32, 0.3, 1.0, 3.0][(i / 32) % 4];
        }
        let mut work = MmaWork::default();
        for e in 0..mats as u32 {
            let rows: Vec<(u32, u32)> = (0..nt as u32).filter(|t| t % mats as u32 == e).map(|t| (t, t)).collect();
            work.push(e, &rows);
        }
        let (items, xidx, yidx) = (DeviceBuffer::from_slice(ctx, &work.items)?, DeviceBuffer::from_slice(ctx, &work.xidx)?, DeviceBuffer::from_slice(ctx, &work.yidx)?);
        let (n_items, idx_len) = ((work.items.len() / 3) as u32, work.xidx.len() as u32);
        let quantized = |x: &[f32]| -> Result<QAct> {
            let dx = DeviceBuffer::from_slice(ctx, x)?;
            let mut qa = QAct::with_f16(ctx, k as u32, nt as u32)?;
            atomic.quantize(&stream, &dx, k as u32, nt as u32, &mut qa)?;
            stream.synchronize()?;
            Ok(qa)
        };
        let run = |g: &Gemv, qa: &QAct| -> Result<Vec<f32>> {
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
            g.launch_mma(&stream, &m, qa, nt as u32, &mut y, nt as u32, &items, n_items, &xidx, &yidx, idx_len)?;
            stream.synchronize()?;
            y.to_vec()
        };
        // CPU reference on the operands the kernel multiplies: f16 activations and weights
        // dequantised to f16 (Q8_0: int8 x f16 scale rounded once; NVFP4: E2M1 x E4M3 is exact
        // in f16), products summed in f64. Token t uses matrix t % mats.
        let w = astral_quant::dequantize(gt, &raw, mats * n * k)?;
        let (mut want, mut l1) = (vec![0f32; nt * n], vec![0f64; nt * n]);
        for t in 0..nt {
            let e = t % mats;
            let xr: Vec<f64> = x[t * k..(t + 1) * k].iter().map(|&v| astral_quant::round_through_f16(v) as f64).collect();
            for r in 0..n {
                let (mut acc, mut a) = (0f64, 0f64);
                for (wv, xv) in w[(e * n + r) * k..(e * n + r + 1) * k].iter().zip(&xr) {
                    let p = astral_quant::round_through_f16(*wv) as f64 * xv;
                    acc += p;
                    a += p.abs();
                }
                want[t * n + r] = acc as f32;
                l1[t * n + r] = a;
            }
        }
        let tol = 1e-5;
        let check = |y: &[f32]| (y.iter().filter(|v| **v != 0.0).count(), err_vs_l1(y, &want, &l1));
        let case = |what: &str| format!("{ty:?} n{n} k{k} t{nt}: {what}");
        let qa = quantized(&x)?;
        let (d1, d2, a1) = (run(&det, &qa)?, run(&det, &qa)?, run(&atomic, &qa)?);
        let (nz, error) = check(&d1);
        out.push(exact("gemm_mma3 f16 activations", case("output nonzero"), nz == d1.len(), Some(format!("{nz} of {} nonzero", d1.len()))));
        out.push(CaseResult { kernel: "gemm_mma3 f16 activations", case: case("vs f16-operand reference"), error, tolerance: tol, pass: error.max_scaled <= tol, info: None });
        // One activation of the last token changed: that token's outputs move, no other's.
        let mut x2 = x.clone();
        x2[(nt - 1) * k + 7] += 0.5;
        let y2 = run(&det, &quantized(&x2)?)?;
        let moved = |t: usize| (0..n).filter(|&r| d1[t * n + r].to_bits() != y2[t * n + r].to_bits()).count();
        let (last, others) = (moved(nt - 1), (0..nt - 1).map(moved).sum::<usize>());
        out.push(exact(
            "gemm_mma3 f16 activations",
            case("one input moves only its token"),
            last >= n / 2 && others == 0,
            Some(format!("{last} of {n} outputs of that token, {others} of the others")),
        ));
        // Negative control: the f16 plane as allocated (zero), which is what an earlier version
        // of this test multiplied. Both checks above must reject it.
        let (bnz, berr) = check(&run(&det, &QAct::with_f16(ctx, k as u32, nt as u32)?)?);
        out.push(exact(
            "gemm_mma3 f16 activations",
            case("negative control: unwritten f16 plane rejected"),
            bnz != d1.len() && berr.max_scaled > tol,
            Some(format!("{bnz} nonzero, scaled error {:.2e}", berr.max_scaled)),
        ));
        let same = d1.iter().zip(&d2).all(|(a, b)| a.to_bits() == b.to_bits());
        out.push(CaseResult { kernel: "gemm_mma3 split-K workspace", case: case("repeat bit-identical"), error: err_vs_l1(&d2, &d1, &l1), tolerance: 0.0, pass: same, info: None });
        let error = err_vs_l1(&d1, &a1, &l1);
        out.push(CaseResult { kernel: "gemm_mma3 split-K workspace", case: case("vs atomic adds"), error, tolerance: tol, pass: error.max_scaled <= tol, info: None });
    }
    // Loop-controller projection for a short prefill (dim 2304, rank 64).
    let ops = InklingOps::new(&reg)?;
    let (dim, rank, nt) = (2304usize, 64usize, 7usize);
    let up = |r: &mut Rng, n: usize, k: usize| -> Result<GemvMatrix> {
        let w = r.vec_f32(n * k, 0.05);
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        GemvMatrix::upload(ctx, GemvType::F32, n as u32, k as u32, 1, &bytes, &[], None)
    };
    let (wd, wgf) = (up(&mut rng, rank, 2 * dim)?, up(&mut rng, 2 * dim, rank)?);
    let x = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * dim, 1.0))?;
    let msg = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * dim, 1.0))?;
    let ctrl = || -> Result<Vec<f32>> {
        let mut rms = DeviceBuffer::<f32>::zeroed(ctx, 2 * nt)?;
        let mut cd = DeviceBuffer::<f32>::zeroed(ctx, (1 + CTRL_T_SPLITS as usize) * nt * rank)?;
        let mut gf = DeviceBuffer::<f32>::zeroed(ctx, nt * 2 * dim)?;
        let mut o = DeviceBuffer::<f32>::zeroed(ctx, nt * dim)?;
        ops.ctrl_t(&stream, &wd, &wgf, &x, dim, &msg, dim, &mut rms, &mut cd, &mut gf, &mut o, dim as u32, nt as u32)?;
        stream.synchronize()?;
        o.to_vec()
    };
    let (c1, c2) = (ctrl()?, ctrl()?);
    let same = c1.iter().zip(&c2).all(|(a, b)| a.to_bits() == b.to_bits());
    let l1 = vec![1.0f64; c1.len()];
    out.push(CaseResult { kernel: "ctrl_t split-K", case: format!("dim{dim} rank{rank} t{nt}: repeat bit-identical"), error: err_vs_l1(&c2, &c1, &l1), tolerance: 0.0, pass: same, info: None });
    Ok(())
}

/// General GEMV (all four weight types) vs the CPU decoders on the original GGUF bytes,
/// including the expert-id path with per-expert scales.
pub(super) fn gemv_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let gemv = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x6E3);
    let cases: &[(GemvType, usize, usize)] = &[
        (GemvType::F32, 128, 2304),    // router
        (GemvType::F32, 64, 4608),     // loop controller down
        (GemvType::Bf16, 24, 2304),    // sink projection
        (GemvType::Bf16, 32, 2304),    // conv tap projection
        (GemvType::Q8_0, 3072, 2304),  // attention q / gate
        (GemvType::Q8_0, 2304, 3072),  // attention output
        (GemvType::Nvfp4, 2304, 2304), // expert gate_up
        (GemvType::Nvfp4, 2304, 1152), // expert down
    ];
    let ggml = |t: GemvType| match t {
        GemvType::F32 => astral_quant::GgmlType::F32,
        GemvType::Bf16 => astral_quant::GgmlType::Bf16,
        GemvType::Q8_0 => astral_quant::GgmlType::Q8_0,
        GemvType::Nvfp4 => astral_quant::GgmlType::Nvfp4,
        t => iq_ggml(t),
    };
    for &(ty, n, k) in cases {
        let mats = 3usize;
        let raw = random_ggml(&mut rng, ty, mats, n, k);
        let (qs, aux) = match ty {
            GemvType::Q8_0 => astral_quant::repack_q8_0(&raw)?,
            GemvType::Nvfp4 => astral_quant::repack_nvfp4(&raw)?,
            _ => (raw.clone(), Vec::new()),
        };
        let scales = [0.5f32, 2.0, 1.25];
        let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, mats as u32, &qs, &aux, Some(&scales))?;
        let w = astral_quant::dequantize(ggml(ty), &raw, mats * n * k)?;
        // Expert path: slots use matrices [2, 0, 1], each with its own x.
        let ids = [2i32, 0, 1];
        let x = rng.vec_f32(mats * k, 1.0);
        let dx = DeviceBuffer::from_slice(ctx, &x)?;
        let mut dy = DeviceBuffer::<f32>::zeroed(ctx, mats * n)?;
        gemv.launch_ids_checked(&stream, &m, &dx, k as u32, &mut dy, &ids)?;
        let got = dy.to_vec()?;
        let (mut want, mut l1) = (vec![0f32; mats * n], vec![0f64; mats * n]);
        for (sl, &e) in ids.iter().enumerate() {
            for r in 0..n {
                let row = &w[(e as usize * n + r) * k..(e as usize * n + r + 1) * k];
                let (mut acc, mut a) = (0f64, 0f64);
                for (wv, xv) in row.iter().zip(&x[sl * k..(sl + 1) * k]) {
                    acc += *wv as f64 * *xv as f64;
                    a += (*wv as f64 * *xv as f64).abs();
                }
                want[sl * n + r] = (acc * scales[e as usize] as f64) as f32;
                l1[sl * n + r] = a * scales[e as usize] as f64;
            }
        }
        let error = err_vs_l1(&got, &want, &l1);
        out.push(CaseResult { kernel: "astral_gemv (ids)", case: format!("{ty:?} n{n} k{k}"), error, tolerance: 4e-6, pass: error.max_scaled <= 4e-6, info: None });
    }
    let (n, k, mats) = (64usize, 64usize, 3usize);
    let raw = random_ggml(&mut rng, GemvType::Nvfp4, mats, n, k);
    let (qs, aux) = astral_quant::repack_nvfp4(&raw)?;
    let scales = [0.5f32, 2.0, 1.25];
    let no_scale = GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, mats as u32, &qs, &aux, None)?;
    let with_scale = GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, mats as u32, &qs, &aux, Some(&scales))?;
    let want_base = qs.len() + aux.len();
    let want_scaled = want_base + 4 * mats;
    out.push(exact(
        "GemvMatrix::bytes",
        format!("Nvfp4 n{n} k{k} x{mats}: mat_scale adds 4 * n_mats bytes"),
        no_scale.bytes() == want_base && with_scale.bytes() == want_scaled,
        Some(format!("without mat_scale {} (expected {want_base}), with mat_scale {} (expected {want_scaled})", no_scale.bytes(), with_scale.bytes())),
    ));
    Ok(())
}
