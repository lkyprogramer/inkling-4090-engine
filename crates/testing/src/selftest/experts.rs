// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Routed experts and the IQ formats.

use super::*;

/// Q4-14: `Qwen4Ops::argmax_rows` against the host's first-largest argmax: random vocabulary-sized rows, and
/// rows (`stride` > `n`, larger padding that must be ignored) with ties, NaN, infinities, signed zeros and
/// nothing above -inf.
/// Q4-14d: the P1 prefill kernels. astral_gemm_bf16_tf32 against an f64 reference on its operands (BF16 weights,
/// TF32-rounded activations), against the GEMV (P0) within the TF32 rounding, and a row's outputs keeping their bits in
/// a shorter launch. The routed-expert path (Gemv::sort_slots, astral_moe_mma_items, Gemv::launch_mma with f16
/// activations) against an f64 reference on f16-rounded activations and the per-expert scale, ids clamped as the GEMV
/// clamps them.
pub(super) fn q4_p1_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_q8_f16(false);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x14D);
    // cvt.rna.tf32.f32 on finite values: round the magnitude to 10 mantissa bits, ties away from zero.
    let tf32 = |v: f32| f32::from_bits(v.to_bits().wrapping_add(0x1000) & 0xffff_e000) as f64;
    // (4096, 512, 256) takes the 64 x 64 entry and its 9-row launch the 32 x 32 one; the others take 32 x 32 throughout.
    for &(n, k, rows) in &[(1025usize, 2048usize, 130usize), (2048, 512, 9), (256, 2048, 64), (192, 4096, 70), (4096, 512, 256)] {
        let raw = random_ggml(&mut rng, GemvType::Bf16, 1, n, k);
        let w: Vec<f32> = raw.as_chunks::<2>().0.iter().map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)).collect();
        let m = GemvMatrix::upload(ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], None)?;
        let x = rng.vec_f32(rows * k, 1.0);
        let dx = DeviceBuffer::from_slice(ctx, &x)?;
        let run = |r: usize| -> Result<Vec<f32>> {
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, r * n)?;
            g.launch_tf32(&stream, &m, &dx, k as u32, &mut y, r as u32)?;
            stream.synchronize()?;
            y.to_vec()
        };
        let (full, part) = (run(rows)?, run(9)?);
        let zid = DeviceBuffer::<i32>::zeroed(ctx, rows)?;
        let mut y0 = DeviceBuffer::<f32>::zeroed(ctx, rows * n)?;
        g.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &zid)?;
        stream.synchronize()?;
        let p0 = y0.to_vec()?;
        let (mut want, mut l1) = (vec![0f32; rows * n], vec![0f64; rows * n]);
        for t in 0..rows {
            let xr: Vec<f64> = x[t * k..(t + 1) * k].iter().map(|&v| tf32(v)).collect();
            for r in 0..n {
                let (mut acc, mut a) = (0f64, 0f64);
                for (wv, xv) in w[r * k..(r + 1) * k].iter().zip(&xr) {
                    let p = f64::from(*wv) * xv;
                    acc += p;
                    a += p.abs();
                }
                want[t * n + r] = acc as f32;
                l1[t * n + r] = a;
            }
        }
        let case = |what: &str| format!("n{n} k{k} rows {rows}: {what}");
        let nz = full.iter().filter(|v| **v != 0.0).count();
        let error = err_vs_l1(&full, &want, &l1);
        let info = Some(format!("{nz} of {} outputs nonzero", full.len()));
        out.push(CaseResult { kernel: "astral_gemm_bf16_tf32", case: case("vs TF32-operand reference"), error, tolerance: 1e-5, pass: nz == full.len() && error.max_scaled <= 1e-5, info });
        let error = err_vs_l1(&full, &p0, &l1);
        out.push(CaseResult { kernel: "astral_gemm_bf16_tf32", case: case("vs the GEMV (P0)"), error, tolerance: 1e-3, pass: error.max_scaled <= 1e-3, info: None });
        let same = part.iter().zip(&full).all(|(a, b)| a.to_bits() == b.to_bits());
        out.push(exact("astral_gemm_bf16_tf32", case("the first 9 rows keep their bits in a 9-row launch"), same, None));
    }
    // Q4-17a: astral_gemm_q8_0_tf32 on random Q8_0 blocks, the same three checks against the dequantised weights
    // (q * f16 d, exact in f64) and the Q8_0 GEMV.
    for &(n, k, rows) in &[(1025usize, 2048usize, 130usize), (2048, 512, 9), (256, 2048, 64), (192, 4096, 70), (4096, 512, 256)] {
        let raw = random_ggml(&mut rng, GemvType::Q8_0, 1, n, k);
        let mut w = vec![0f64; n * k];
        for (b, blk) in raw.as_chunks::<34>().0.iter().enumerate() {
            let d = f64::from(astral_quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
            for j in 0..32 {
                w[b * 32 + j] = d * f64::from(blk[2 + j] as i8);
            }
        }
        let (qs, aux) = astral_quant::repack_q8_0(&raw)?;
        let m = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &aux, None)?;
        let x = rng.vec_f32(rows * k, 1.0);
        let dx = DeviceBuffer::from_slice(ctx, &x)?;
        let run = |g: &Gemv, r: usize| -> Result<Vec<f32>> {
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, r * n)?;
            g.launch_tf32(&stream, &m, &dx, k as u32, &mut y, r as u32)?;
            stream.synchronize()?;
            y.to_vec()
        };
        let (full, part) = (run(&g, rows)?, run(&g, 9)?);
        // M4-C: the f16 entries on the same inputs.
        g.set_q8_f16(true);
        let (full16, part16) = (run(&g, rows)?, run(&g, 9)?);
        g.set_q8_f16(false);
        let zid = DeviceBuffer::<i32>::zeroed(ctx, rows)?;
        let mut y0 = DeviceBuffer::<f32>::zeroed(ctx, rows * n)?;
        g.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &zid)?;
        stream.synchronize()?;
        let p0 = y0.to_vec()?;
        let (mut want, mut l1) = (vec![0f32; rows * n], vec![0f64; rows * n]);
        for t in 0..rows {
            let xr: Vec<f64> = x[t * k..(t + 1) * k].iter().map(|&v| tf32(v)).collect();
            for r in 0..n {
                let (mut acc, mut a) = (0f64, 0f64);
                for (wv, xv) in w[r * k..(r + 1) * k].iter().zip(&xr) {
                    let p = wv * xv;
                    acc += p;
                    a += p.abs();
                }
                want[t * n + r] = acc as f32;
                l1[t * n + r] = a;
            }
        }
        let case = |what: &str| format!("n{n} k{k} rows {rows}: {what}");
        let nz = full.iter().filter(|v| **v != 0.0).count();
        let error = err_vs_l1(&full, &want, &l1);
        let info = Some(format!("{nz} of {} outputs nonzero", full.len()));
        out.push(CaseResult { kernel: "astral_gemm_q8_0_tf32", case: case("vs TF32-operand reference"), error, tolerance: 1e-5, pass: nz == full.len() && error.max_scaled <= 1e-5, info });
        let error = err_vs_l1(&full, &p0, &l1);
        out.push(CaseResult { kernel: "astral_gemm_q8_0_tf32", case: case("vs the Q8_0 GEMV (P0)"), error, tolerance: 1e-3, pass: error.max_scaled <= 1e-3, info: None });
        let same = part.iter().zip(&full).all(|(a, b)| a.to_bits() == b.to_bits());
        out.push(exact("astral_gemm_q8_0_tf32", case("the first 9 rows keep their bits in a 9-row launch"), same, None));
        let (mut want16, mut l16) = (vec![0f32; rows * n], vec![0f64; rows * n]);
        for t in 0..rows {
            let xr: Vec<f64> = x[t * k..(t + 1) * k].iter().map(|&v| f64::from(astral_quant::f16_to_f32(astral_quant::f32_to_f16(v)))).collect();
            for r in 0..n {
                let (mut acc, mut a) = (0f64, 0f64);
                for (wv, xv) in w[r * k..(r + 1) * k].iter().zip(&xr) {
                    let p = wv * xv;
                    acc += p;
                    a += p.abs();
                }
                want16[t * n + r] = acc as f32;
                l16[t * n + r] = a;
            }
        }
        let nz = full16.iter().filter(|v| **v != 0.0).count();
        let error = err_vs_l1(&full16, &want16, &l16);
        let info = Some(format!("{nz} of {} outputs nonzero", full16.len()));
        out.push(CaseResult { kernel: "astral_gemm_q8_0_f16", case: case("vs f16-operand reference"), error, tolerance: 1e-5, pass: nz == full16.len() && error.max_scaled <= 1e-5, info });
        let error = err_vs_l1(&full16, &full, &l1);
        out.push(CaseResult { kernel: "astral_gemm_q8_0_f16", case: case("vs astral_gemm_q8_0_tf32 (activation rounding)"), error, tolerance: 1e-3, pass: error.max_scaled <= 1e-3, info: None });
        let same = part16.iter().zip(&full16).all(|(a, b)| a.to_bits() == b.to_bits());
        out.push(exact("astral_gemm_q8_0_f16", case("the first 9 rows keep their bits in a 9-row launch"), same, None));
    }
    let mats = 32usize;
    let mut pick = |t: usize, k: usize| -> Vec<i32> {
        let mut v = Vec::with_capacity(t * k);
        for _ in 0..t {
            let mut row: Vec<i32> = Vec::with_capacity(k);
            while row.len() < k {
                let e = (rng.next_u64() % mats as u64) as i32;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            v.extend(row);
        }
        v
    };
    let prefill = pick(64, 8);
    let short = pick(9, 8);
    let mut clamped = pick(10, 8);
    clamped[3] = -1;
    clamped[17] = 999;
    clamped[40] = i32::MAX;
    let id_sets: [(&str, Vec<i32>); 3] = [("prefill", prefill), ("short", short), ("clamped", clamped)];
    for &(n, k) in &[(256usize, 2048usize), (512, 512)] {
        let raw = random_ggml(&mut rng, GemvType::Nvfp4, mats, n, k);
        let (qs, aux) = astral_quant::repack_nvfp4(&raw)?;
        let w = astral_quant::dequantize(astral_quant::GgmlType::Nvfp4, &raw, mats * n * k)?;
        let scales: Vec<f32> = (0..mats).map(|e| 0.5 + 0.0625 * e as f32).collect();
        let m = GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, mats as u32, &qs, &aux, Some(scales.as_slice()))?;
        for (name, ids) in &id_sets {
            let slots = ids.len();
            let x = rng.vec_f32(slots * k, 1.0);
            let (dx, dids) = (DeviceBuffer::from_slice(ctx, &x)?, DeviceBuffer::from_slice(ctx, ids)?);
            let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, slots)?, DeviceBuffer::<i32>::zeroed(ctx, mats + 1)?);
            let max_items = mats + slots.div_ceil(astral_kernels::ops::MMA_TOKENS);
            let (mut items, mut idx) = (DeviceBuffer::<u32>::zeroed(ctx, 3 * max_items)?, DeviceBuffer::<u32>::zeroed(ctx, slots)?);
            let mut qa = QAct::with_f16(ctx, k as u32, slots as u32)?;
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
            g.sort_slots(&stream, &dids, mats as u32, &mut order, &mut start)?;
            let ni = g.moe_mma_items(&stream, &order, &start, slots as u32, mats as u32, &mut items, &mut idx)?;
            g.quantize(&stream, &dx, k as u32, slots as u32, &mut qa)?;
            g.launch_mma(&stream, &m, &qa, slots as u32, &mut y, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
            stream.synchronize()?;
            let got = y.to_vec()?;
            let (mut want, mut l1) = (vec![0f32; slots * n], vec![0f64; slots * n]);
            for (s, &id) in ids.iter().enumerate() {
                let e = (id as u32).min(mats as u32 - 1) as usize;
                let xr: Vec<f64> = x[s * k..(s + 1) * k].iter().map(|&v| f64::from(astral_quant::round_through_f16(v))).collect();
                for r in 0..n {
                    let (mut acc, mut a) = (0f64, 0f64);
                    for (wv, xv) in w[(e * n + r) * k..(e * n + r + 1) * k].iter().zip(&xr) {
                        let p = f64::from(*wv) * xv;
                        acc += p;
                        a += p.abs();
                    }
                    want[s * n + r] = (acc * f64::from(scales[e])) as f32;
                    l1[s * n + r] = a * f64::from(scales[e]);
                }
            }
            let nz = got.iter().filter(|v| **v != 0.0).count();
            let error = err_vs_l1(&got, &want, &l1);
            let case = format!("n{n} k{k} {name} ({slots} slots, {ni} items): vs f16-activation reference");
            let info = Some(format!("{nz} of {} outputs nonzero", got.len()));
            out.push(CaseResult { kernel: "q4 P1 routed experts (launch_mma)", case, error, tolerance: 1e-5, pass: nz == got.len() && error.max_scaled <= 1e-5, info });
        }
    }
    Ok(())
}

pub(super) fn q4_moe_sort_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x14C);
    let mats = 32usize;
    // A prefill launch (128 tokens x 8 distinct of 32 experts), the shortest sorted launch (9 tokens), clamped ids
    // (merging with the last expert's slots), and experts left without slots.
    let mut pick = |t: usize, k: usize| -> Vec<i32> {
        let mut v = Vec::with_capacity(t * k);
        for _ in 0..t {
            let mut row: Vec<i32> = Vec::with_capacity(k);
            while row.len() < k {
                let e = (rng.next_u64() % mats as u64) as i32;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            v.extend(row);
        }
        v
    };
    let prefill = pick(128, 8);
    let short = pick(9, 8);
    let mut clamped = pick(10, 8);
    clamped[3] = -1;
    clamped[17] = 999;
    clamped[40] = i32::MAX;
    let sparse: Vec<i32> = (0..96).map(|i| [1, 4, 30][i % 3]).collect();
    let id_sets: [(&str, Vec<i32>); 4] = [("prefill", prefill), ("short", short), ("clamped", clamped), ("sparse", sparse)];
    for &(n, k, scaled) in &[(1024usize, 2048usize, true), (2048, 512, true), (1024, 2048, false)] {
        let raw = random_ggml(&mut rng, GemvType::Nvfp4, mats, n, k);
        let (qs, aux) = astral_quant::repack_nvfp4(&raw)?;
        let scales: Vec<f32> = (0..mats).map(|e| 0.5 + 0.0625 * e as f32).collect();
        let m = GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, mats as u32, &qs, &aux, scaled.then_some(scales.as_slice()))?;
        for (name, ids) in &id_sets {
            let slots = ids.len();
            let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(slots * k, 1.0))?;
            let dids = DeviceBuffer::from_slice(ctx, ids)?;
            let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, slots)?, DeviceBuffer::<i32>::zeroed(ctx, mats + 1)?);
            let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, slots * n)?, DeviceBuffer::<f32>::zeroed(ctx, slots * n)?);
            g.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &dids)?;
            g.sort_slots(&stream, &dids, mats as u32, &mut order, &mut start)?;
            g.launch_sorted(&stream, &m, &dx, k as u32, &mut y1, &order, &start, slots as u32)?;
            stream.synchronize()?;
            let (a, b) = (y0.to_vec()?, y1.to_vec()?);
            let same = a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits());
            let mut o = order.to_vec()?;
            o.sort_unstable();
            let perm = o.iter().enumerate().all(|(i, &s)| s == i as i32);
            let nonzero = b.iter().filter(|v| **v != 0.0).count();
            let info = Some(format!("{nonzero} of {} outputs nonzero; order a permutation: {perm}", b.len()));
            let case = format!("n{n} k{k} scale {scaled} {name} ({slots} slots): vs launch_ids, bit for bit");
            out.push(exact("astral_gemv_nvfp4_sorted", case, same && perm && nonzero > b.len() / 2, info));
        }
    }
    Ok(())
}

pub(super) fn q4_moe_group_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_moe_group(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x14B);
    let mats = 16usize;
    // Verify-like routing (8 tokens x 8 of a few experts), one expert taking 20 slots (three passes), ids out of range
    // (clamped to the last expert, merging with its slots), the smallest launch, and 64 slots over all experts.
    let verify: Vec<i32> = (0..64).map(|i| ((i % 8) * 2 + (i / 8) % 3) % mats as i32).collect();
    let crowd: Vec<i32> = (0..24).map(|i| if i % 6 == 5 { 2 } else { 4 }).collect();
    let wild = vec![15, -1, 3, 99, 15, 3, 0, i32::MAX];
    let wide: Vec<i32> = (0..64).map(|i| ((i * 7 + 3) % mats) as i32).collect();
    let id_sets: [(&str, Vec<i32>); 5] = [("verify", verify), ("crowd", crowd), ("clamped", wild), ("two", vec![6, 6]), ("wide", wide)];
    for &(n, k, scaled) in &[(1024usize, 2048usize, true), (2048, 512, true), (1024, 2048, false)] {
        let raw = random_ggml(&mut rng, GemvType::Nvfp4, mats, n, k);
        let (qs, aux) = astral_quant::repack_nvfp4(&raw)?;
        let scales: Vec<f32> = (0..mats).map(|e| 0.5 + 0.125 * e as f32).collect();
        let m = GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, mats as u32, &qs, &aux, scaled.then_some(scales.as_slice()))?;
        for (name, ids) in &id_sets {
            let slots = ids.len();
            let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(slots * k, 1.0))?;
            let dids = DeviceBuffer::from_slice(ctx, ids)?;
            let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, slots * n)?, DeviceBuffer::<f32>::zeroed(ctx, slots * n)?);
            g.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &dids)?;
            g.launch_ids_grouped(&stream, &m, &dx, k as u32, &mut y1, &dids)?;
            stream.synchronize()?;
            let (a, b) = (y0.to_vec()?, y1.to_vec()?);
            let same = a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits());
            let nonzero = b.iter().filter(|v| **v != 0.0).count();
            let info = Some(format!("{nonzero} of {} outputs nonzero", b.len()));
            let case = format!("n{n} k{k} scale {scaled} {name} ({slots} slots): vs launch_ids, bit for bit");
            out.push(exact("astral_gemv_nvfp4_grouped", case, same && nonzero > b.len() / 2, info));
        }
    }
    Ok(())
}

/// Random GGUF-format bytes for `n_mats` matrices of `n x k` elements of type `ty`, with scales
/// chosen so values stay well scaled.
pub(super) fn random_ggml(rng: &mut Rng, ty: GemvType, n_mats: usize, n: usize, k: usize) -> Vec<u8> {
    let elems = n_mats * n * k;
    match ty {
        GemvType::F32 => rng.vec_f32(elems, 1.0).iter().flat_map(|v| v.to_le_bytes()).collect(),
        GemvType::Bf16 => rng.vec_f32(elems, 1.0).iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect(),
        GemvType::Q8_0 => (0..elems / 32)
            .flat_map(|_| {
                let d = astral_quant::f32_to_f16(0.01 + (rng.next_u64() % 100) as f32 * 1e-4);
                let mut b = d.to_le_bytes().to_vec();
                b.extend((0..32).map(|_| rng.next_u64() as u8));
                b
            })
            .collect(),
        GemvType::Nvfp4 => (0..elems / 64)
            .flat_map(|_| {
                let mut b: Vec<u8> = (0..4).map(|_| 0x30 + (rng.next_u64() % 24) as u8).collect(); // scales ~0.25..4
                b.extend((0..32).map(|_| rng.next_u64() as u8));
                b
            })
            .collect(),
        // Q4-17Q H2a: random IQ blocks (every grid index and sign pattern is valid) with a block scale of 0.002..0.012.
        t => {
            let bb = t.iq_block_bytes().expect("IQ type");
            (0..elems / 256)
                .flat_map(|_| {
                    let mut b: Vec<u8> = (0..bb).map(|_| rng.next_u64() as u8).collect();
                    let d = astral_quant::f32_to_f16(0.002 + (rng.next_u64() % 100) as f32 * 1e-4);
                    if t == GemvType::Iq1M {
                        // IQ1_M keeps its f16 scale in the top nibbles of the four scale words (bytes 48..56).
                        for i in 0..4 {
                            b[49 + 2 * i] = (b[49 + 2 * i] & 0x0f) | ((((d >> (4 * i)) & 0xf) as u8) << 4);
                        }
                    } else {
                        b[..2].copy_from_slice(&d.to_le_bytes());
                        if t == GemvType::Q4K {
                            // The offsets' own f16 scale: offsets of up to half the largest weight.
                            b[2..4].copy_from_slice(&astral_quant::f32_to_f16(0.02 + (rng.next_u64() % 100) as f32 * 1e-3).to_le_bytes());
                        }
                    }
                    b
                })
                .collect()
        }
    }
}

/// Q4-17Q H2b step 2: `astral_gemm_<iq>_mma` (P1 work items, f16 activations) vs the CPU decoders with f16-rounded
/// activations, for the six IQ types at both expert shapes, with clamped ids and per-expert scales.
pub(super) fn q4_iq_mma_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_iq_s8(false);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A4);
    let mats = 8usize;
    let mut ids: Vec<i32> = (0..72 * 4).map(|_| (rng.next_u64() % mats as u64) as i32).collect();
    ids[5] = -1;
    ids[77] = 999;
    let slots = ids.len();
    let types = [GemvType::Iq1M, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq3Xxs, GemvType::Iq3S, GemvType::Iq4Xs];
    for ty in types {
        for (n, k) in [(1024usize, 2048usize), (2048, 512)] {
            let raw = random_ggml(&mut rng, ty, mats, n, k);
            let w = astral_quant::dequantize(iq_ggml(ty), &raw, mats * n * k)?;
            let scales: Vec<f32> = (0..mats).map(|e| 0.5 + 0.0625 * e as f32).collect();
            let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, mats as u32, &raw, &[], Some(scales.as_slice()))?;
            let x = rng.vec_f32(slots * k, 1.0);
            let (dx, dids) = (DeviceBuffer::from_slice(ctx, &x)?, DeviceBuffer::from_slice(ctx, &ids)?);
            let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, slots)?, DeviceBuffer::<i32>::zeroed(ctx, mats + 1)?);
            let max_items = mats + slots.div_ceil(astral_kernels::ops::MMA_TOKENS);
            let (mut items, mut idx) = (DeviceBuffer::<u32>::zeroed(ctx, 3 * max_items)?, DeviceBuffer::<u32>::zeroed(ctx, slots)?);
            let mut qa = QAct::with_f16(ctx, k as u32, slots as u32)?;
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
            g.sort_slots(&stream, &dids, mats as u32, &mut order, &mut start)?;
            let ni = g.moe_mma_items(&stream, &order, &start, slots as u32, mats as u32, &mut items, &mut idx)?;
            g.quantize(&stream, &dx, k as u32, slots as u32, &mut qa)?;
            g.launch_mma(&stream, &m, &qa, slots as u32, &mut y, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
            stream.synchronize()?;
            let got = y.to_vec()?;
            // Same valid work list and inputs, but no f16 copy for the non-S8 IQ kernel.
            let mut qd = QAct::new(ctx, k as u32, slots as u32)?;
            g.quantize(&stream, &dx, k as u32, slots as u32, &mut qd)?;
            let rejected = match g.launch_mma(&stream, &m, &qd, slots as u32, &mut y, slots as u32, &items, ni, &idx, &idx, slots as u32) {
                Err(AstralError::Invalid(msg)) if msg.contains("f16") => true,
                Err(e) => return Err(e),
                Ok(()) => false,
            };
            stream.synchronize()?;
            let untouched = got.iter().zip(y.to_vec()?).all(|(a, b)| a.to_bits() == b.to_bits());
            out.push(exact(
                "astral_gemm_iq_mma",
                format!("{ty:?} n{n} k{k}: reject missing f16 activations with IQ S8 off"),
                rejected && untouched,
                Some(format!("rejected {rejected}, output untouched {untouched}")),
            ));
            let (mut want, mut l1) = (vec![0f32; slots * n], vec![0f64; slots * n]);
            for (s, &id) in ids.iter().enumerate() {
                let e = (id as u32).min(mats as u32 - 1) as usize;
                let xr: Vec<f64> = x[s * k..(s + 1) * k].iter().map(|&v| f64::from(astral_quant::round_through_f16(v))).collect();
                for r in 0..n {
                    let (mut acc, mut a) = (0f64, 0f64);
                    for (wv, xv) in w[(e * n + r) * k..(e * n + r + 1) * k].iter().zip(&xr) {
                        let p = f64::from(*wv) * xv;
                        acc += p;
                        a += p.abs();
                    }
                    want[s * n + r] = (acc * f64::from(scales[e])) as f32;
                    l1[s * n + r] = a * f64::from(scales[e]);
                }
            }
            let nz = got.iter().filter(|v| **v != 0.0).count();
            let error = err_vs_l1(&got, &want, &l1);
            let info = Some(format!("{nz} of {} outputs nonzero; {ni} items", got.len()));
            out.push(CaseResult {
                kernel: "astral_gemm_iq_mma",
                case: format!("{ty:?} n{n} k{k} {slots} slots: vs f16-activation reference"),
                error,
                tolerance: 1e-5,
                pass: nz == got.len() && error.max_scaled <= 1e-5,
                info,
            });
        }
    }
    Ok(())
}

/// Q4-21: `astral_gemm_{iq2_xxs,iq3_xxs,iq3_s}_s8` (`Gemv::set_iq_s8`) vs the CPU decoders on the int8 activations it reads (values times
/// per-32 scales from `QAct::to_host`), at both expert shapes with clamped ids and per-expert scales, and one shape whose
/// grid splits K (few items), whose partial sums go through the deterministic split workspace.
pub(super) fn q4_iq_s8_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_iq_s8(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A58);
    let mats = 8usize;
    let shapes = [(GemvType::Iq3S, 1024usize, 2048usize, 288usize), (GemvType::Iq3S, 2048, 512, 288), (GemvType::Iq3S, 1024, 2048, 9)];
    let more = [(GemvType::Iq3Xxs, 1024usize, 2048usize, 288usize), (GemvType::Iq3Xxs, 2048, 512, 288), (GemvType::Iq2Xxs, 1024, 2048, 288), (GemvType::Iq2Xxs, 2048, 512, 288)];
    // Q4-21 ASTRAL_Q4_IQ_T128: items of up to 128 slots (1,100 slots over 8 experts: most items hold more than 64).
    let t128 = [(GemvType::Iq3S, 1024usize, 512usize, 1100usize), (GemvType::Iq3S, 1024, 2048, 288), (GemvType::Iq3Xxs, 1024, 512, 1100), (GemvType::Iq2Xxs, 1024, 512, 1100)];
    let cases = shapes.into_iter().chain(more).map(|c| (c, false)).chain(t128.into_iter().map(|c| (c, true)));
    for ((ty, n, k, slots), wide) in cases {
        g.set_iq_t128(wide);
        let mut ids: Vec<i32> = (0..slots).map(|_| (rng.next_u64() % mats as u64) as i32).collect();
        ids[5] = -1;
        ids[slots - 1] = 999;
        let raw = random_ggml(&mut rng, ty, mats, n, k);
        let w = astral_quant::dequantize(iq_ggml(ty), &raw, mats * n * k)?;
        let scales: Vec<f32> = (0..mats).map(|e| 0.5 + 0.0625 * e as f32).collect();
        let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, mats as u32, &raw, &[], Some(scales.as_slice()))?;
        let x = rng.vec_f32(slots * k, 1.0);
        let (dx, dids) = (DeviceBuffer::from_slice(ctx, &x)?, DeviceBuffer::from_slice(ctx, &ids)?);
        let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, slots)?, DeviceBuffer::<i32>::zeroed(ctx, mats + 1)?);
        let tok = g.iq_s8_tok(&m);
        let max_items = mats + slots.div_ceil(tok as usize);
        let (mut items, mut idx) = (DeviceBuffer::<u32>::zeroed(ctx, 3 * max_items)?, DeviceBuffer::<u32>::zeroed(ctx, slots)?);
        let mut qa = QAct::with_f16(ctx, k as u32, slots as u32)?;
        let mut y = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
        g.sort_slots(&stream, &dids, mats as u32, &mut order, &mut start)?;
        let ni = g.moe_mma_items_tok(&stream, &order, &start, slots as u32, mats as u32, &mut items, &mut idx, tok)?;
        g.quantize(&stream, &dx, k as u32, slots as u32, &mut qa)?;
        g.launch_mma(&stream, &m, &qa, slots as u32, &mut y, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
        stream.synchronize()?;
        let got = y.to_vec()?;
        // Q4-21 ASTRAL_Q4_IQ_RAW: the coalesced raw-block kernels must give the same bits; timed against the direct reads.
        if wide {
            let time = |g: &Gemv, y: &mut DeviceBuffer<f32>| -> Result<f64> {
                let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
                e0.record(&stream)?;
                for _ in 0..20 {
                    g.launch_mma(&stream, &m, &qa, slots as u32, y, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
                }
                e1.record(&stream)?;
                stream.synchronize()?;
                Ok(f64::from(e0.elapsed_ms(&e1)?) * 50.0)
            };
            let t0 = time(&g, &mut y)?;
            g.set_iq_raw(true);
            let mut yr = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
            g.launch_mma(&stream, &m, &qa, slots as u32, &mut yr, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
            stream.synchronize()?;
            let gr = yr.to_vec()?;
            let t1 = time(&g, &mut yr)?;
            // Q4-21 ASTRAL_Q4_IQ_W8: the raw-block kernels on 8 warps, the same bits again.
            g.set_iq_w8(true);
            let mut yw = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
            g.launch_mma(&stream, &m, &qa, slots as u32, &mut yw, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
            stream.synchronize()?;
            let gw = yw.to_vec()?;
            let t2 = time(&g, &mut yw)?;
            g.set_iq_w8(false);
            let same_w = gw.iter().zip(&got).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            out.push(exact(
                "astral_gemm_iq_s8_t128w",
                format!("{ty:?} n{n} k{k} {slots} slots: 8 warps vs direct reads, bit for bit"),
                same_w == got.len(),
                Some(format!("{same_w} of {} equal; {t2:.1} us vs t128r {t1:.1} us", got.len())),
            ));
            g.set_iq_raw(false);
            let same = gr.iter().zip(&got).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            out.push(CaseResult {
                kernel: "astral_gemm_iq_s8_t128r",
                case: format!("{ty:?} n{n} k{k} {slots} slots: raw blocks via shared memory vs direct reads"),
                error: err_vs_l1(&gr, &got, &vec![1.0f64; got.len()]),
                tolerance: 0.0,
                pass: same == got.len(),
                info: Some(format!("{same} of {} equal; {t1:.1} us vs {t0:.1} us", got.len())),
            });
        }
        let (xq, xd) = qa.to_host()?;
        let (mut want, mut l1) = (vec![0f32; slots * n], vec![0f64; slots * n]);
        for (s, &id) in ids.iter().enumerate() {
            let e = (id as u32).min(mats as u32 - 1) as usize;
            let xr: Vec<f64> = (0..k).map(|i| f64::from(xq[s * k + i]) * f64::from(xd[(s * k + i) / 32])).collect();
            for r in 0..n {
                let (mut acc, mut a) = (0f64, 0f64);
                for (wv, xv) in w[(e * n + r) * k..(e * n + r + 1) * k].iter().zip(&xr) {
                    let p = f64::from(*wv) * xv;
                    acc += p;
                    a += p.abs();
                }
                want[s * n + r] = (acc * f64::from(scales[e])) as f32;
                l1[s * n + r] = a * f64::from(scales[e]);
            }
        }
        let nz = got.iter().filter(|v| **v != 0.0).count();
        let error = err_vs_l1(&got, &want, &l1);
        out.push(CaseResult {
            kernel: "astral_gemm_iq_s8",
            case: format!("{ty:?} n{n} k{k} {slots} slots, items of {tok}: vs int8-activation reference"),
            error,
            tolerance: 1e-5,
            pass: nz == got.len() && error.max_scaled <= 1e-5,
            info: Some(format!("{nz} of {} outputs nonzero; {ni} items", got.len())),
        });
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_IQ_LB: IQ2_XS, IQ2_S and IQ1_M (a scale per 16, two k16 mma per 32-group), IQ4_XS and Q4_K, on the raw-block int8 kernels vs the
/// CPU decoders on the int8 activations they read, on 4 and 8 warps, at both expert shapes (items of 128, clamped ids, per-expert
/// scales), and a split-K grid (few items).
pub(super) fn q4_iq_lb_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_iq_s8(true);
    g.set_iq_t128(true);
    g.set_iq_raw(true);
    g.set_iq_lb(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1B16);
    let mats = 8usize;
    for ty in [GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq1M, GemvType::Iq4Xs, GemvType::Q4K] {
        for (n, k, slots) in [(1024usize, 2048usize, 1100usize), (2048, 512, 1100), (1024, 2048, 9)] {
            let mut ids: Vec<i32> = (0..slots).map(|_| (rng.next_u64() % mats as u64) as i32).collect();
            ids[5] = -1;
            ids[slots - 1] = 999;
            let raw = random_ggml(&mut rng, ty, mats, n, k);
            let w = astral_quant::dequantize(iq_ggml(ty), &raw, mats * n * k)?;
            let scales: Vec<f32> = (0..mats).map(|e| 0.5 + 0.0625 * e as f32).collect();
            let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, mats as u32, &raw, &[], Some(scales.as_slice()))?;
            let x = rng.vec_f32(slots * k, 1.0);
            let (dx, dids) = (DeviceBuffer::from_slice(ctx, &x)?, DeviceBuffer::from_slice(ctx, &ids)?);
            let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, slots)?, DeviceBuffer::<i32>::zeroed(ctx, mats + 1)?);
            let tok = g.iq_s8_tok(&m);
            let max_items = mats + slots.div_ceil(tok as usize);
            let (mut items, mut idx) = (DeviceBuffer::<u32>::zeroed(ctx, 3 * max_items)?, DeviceBuffer::<u32>::zeroed(ctx, slots)?);
            let mut qa = QAct::with_f16(ctx, k as u32, slots as u32)?;
            g.sort_slots(&stream, &dids, mats as u32, &mut order, &mut start)?;
            let ni = g.moe_mma_items_tok(&stream, &order, &start, slots as u32, mats as u32, &mut items, &mut idx, tok)?;
            g.quantize(&stream, &dx, k as u32, slots as u32, &mut qa)?;
            let (xq, xd) = qa.to_host()?;
            let (mut want, mut l1) = (vec![0f32; slots * n], vec![0f64; slots * n]);
            for (s, &id) in ids.iter().enumerate() {
                let e = (id as u32).min(mats as u32 - 1) as usize;
                let xr: Vec<f64> = (0..k).map(|i| f64::from(xq[s * k + i]) * f64::from(xd[(s * k + i) / 32])).collect();
                for r in 0..n {
                    let (mut acc, mut a) = (0f64, 0f64);
                    for (wv, xv) in w[(e * n + r) * k..(e * n + r + 1) * k].iter().zip(&xr) {
                        let p = f64::from(*wv) * xv;
                        acc += p;
                        a += p.abs();
                    }
                    want[s * n + r] = (acc * f64::from(scales[e])) as f32;
                    l1[s * n + r] = a * f64::from(scales[e]);
                }
            }
            for w8 in [false, true] {
                g.set_iq_w8(w8);
                let mut y = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
                g.launch_mma(&stream, &m, &qa, slots as u32, &mut y, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
                stream.synchronize()?;
                let got = y.to_vec()?;
                let nz = got.iter().filter(|v| **v != 0.0).count();
                let error = err_vs_l1(&got, &want, &l1);
                out.push(CaseResult {
                    kernel: if w8 { "astral_gemm_iq_s8_t128w" } else { "astral_gemm_iq_s8_t128r" },
                    case: format!("{ty:?} n{n} k{k} {slots} slots, items of {tok}: raw blocks vs int8-activation reference"),
                    error,
                    tolerance: 1e-5,
                    pass: tok == 128 && nz == got.len() && error.max_scaled <= 1e-5,
                    info: Some(format!("{nz} of {} outputs nonzero; {ni} items", got.len())),
                });
            }
            g.set_iq_w8(false);
        }
    }
    Ok(())
}

/// The GGUF type of an IQ [`GemvType`].
pub(super) fn iq_ggml(t: GemvType) -> astral_quant::GgmlType {
    use astral_quant::GgmlType as G;
    match t {
        GemvType::Iq1M => G::Iq1M,
        GemvType::Iq2Xxs => G::Iq2Xxs,
        GemvType::Iq2Xs => G::Iq2Xs,
        GemvType::Iq2S => G::Iq2S,
        GemvType::Iq3Xxs => G::Iq3Xxs,
        GemvType::Iq3S => G::Iq3S,
        GemvType::Iq4Xs => G::Iq4Xs,
        GemvType::Q4K => G::Q4K,
        t => panic!("{t:?} is not an IQ type"),
    }
}

/// Q4-17Q H2a: the IQ expert GEMV (`astral_gemv_iq*`) vs `astral_quant::iq` (bit-exact to llama.cpp) for the six
/// types of the ISTA GSQ-RCO GGUF, at the Qwen4 expert shapes (gate_up 1024 x 2048, down 2048 x 512), through the id
/// path with per-expert scales; the grouped (2..=64 slots) and sorted (prefill) kernels must give the same bits, and a
/// slot's output must not depend on how many slots share the launch.
pub(super) fn q4_iq_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let gemv = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A3);
    let types = [GemvType::Iq1M, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq3Xxs, GemvType::Iq3S, GemvType::Iq4Xs, GemvType::Q4K];
    for ty in types {
        for (n, k) in [(1024usize, 2048usize), (2048, 512)] {
            let mats = 3usize;
            let raw = random_ggml(&mut rng, ty, mats, n, k);
            let scales = [0.5f32, 2.0, 1.25];
            let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, mats as u32, &raw, &[], Some(&scales))?;
            let w = astral_quant::dequantize(iq_ggml(ty), &raw, mats * n * k)?;
            let ids = [2i32, 0, 1, 2, 2, 0];
            let x = rng.vec_f32(ids.len() * k, 1.0);
            let dx = DeviceBuffer::from_slice(ctx, &x)?;
            let mut dy = DeviceBuffer::<f32>::zeroed(ctx, ids.len() * n)?;
            gemv.launch_ids_checked(&stream, &m, &dx, k as u32, &mut dy, &ids)?;
            let got = dy.to_vec()?;
            let (mut want, mut l1) = (vec![0f32; ids.len() * n], vec![0f64; ids.len() * n]);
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
            out.push(CaseResult { kernel: "astral_gemv_iq (ids)", case: format!("{ty:?} n{n} k{k}"), error, tolerance: 4e-6, pass: error.max_scaled <= 4e-6, info: None });
            // Grouped entry (astral_gemv_<iq>_grouped at 6 slots; wider launches in q4_iq_group_cases) and one-slot launches: the same bits.
            let dids = DeviceBuffer::from_slice(ctx, &ids)?;
            let mut dg = DeviceBuffer::<f32>::zeroed(ctx, ids.len() * n)?;
            gemv.launch_ids_grouped(&stream, &m, &dx, k as u32, &mut dg, &dids)?;
            // H2b step 1: the sorted kernel (prefill) too.
            let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, ids.len())?, DeviceBuffer::<i32>::zeroed(ctx, mats + 1)?);
            let mut ds = DeviceBuffer::<f32>::zeroed(ctx, ids.len() * n)?;
            gemv.sort_slots(&stream, &dids, mats as u32, &mut order, &mut start)?;
            gemv.launch_sorted(&stream, &m, &dx, k as u32, &mut ds, &order, &start, ids.len() as u32)?;
            let mut one = Vec::with_capacity(ids.len() * n);
            for (sl, &e) in ids.iter().enumerate() {
                let x1 = DeviceBuffer::from_slice(ctx, &x[sl * k..(sl + 1) * k])?;
                let mut y1 = DeviceBuffer::<f32>::zeroed(ctx, n)?;
                gemv.launch_ids_checked(&stream, &m, &x1, k as u32, &mut y1, &[e])?;
                one.extend(y1.to_vec()?);
            }
            stream.synchronize()?;
            let (g, so) = (dg.to_vec()?, ds.to_vec()?);
            let same = got.iter().zip(&g).chain(got.iter().zip(&one)).chain(got.iter().zip(&so)).all(|(a, b)| a.to_bits() == b.to_bits());
            out.push(exact("astral_gemv_iq launch-invariant", format!("{ty:?} n{n} k{k}: grouped + sorted + 1-slot == ids"), same, None));
        }
    }
    Ok(())
}

/// Q4-17Q H2b (v3.0.413 coverage): `astral_gemv_<iq>_grouped` at verify widths of 4, 5 and 8 tokens (32, 40 and 64 slots, top 8
/// distinct per token): one expert in every token (4, 5 or 8 slots: one or two passes of the kernel's 4-slot loop), slots 31 / 32
/// on either side of the two ballots and slot 63. Bits of `launch_ids` (checked against the CPU reference in [`q4_iq_cases`]).
pub(super) fn q4_iq_group_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_moe_group(true);
    g.set_iq_mrx(false);
    // L1 (v3.0.421): the multi-row kernels at every slot-count range (8, 16, 24+ slots).
    let mut gm = Gemv::new(&reg)?;
    gm.set_moe_group(true);
    gm.set_iq_mrx(true);
    // L1 (v3.0.425, B class): the int8-activation kernels (IQ3_XXS / IQ3_S).
    let mut gd = Gemv::new(&reg)?;
    gd.set_iq_dq(true);
    gd.set_iq_dq3(false);
    // L4 (v3.0.436, A class): astral_gemv_iq3_s_dq3{a,b,c}, bit for bit the dq kernel.
    let mut gd3 = Gemv::new(&reg)?;
    gd3.set_iq_dq(true);
    gd3.set_iq_dq3(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A4);
    let mats = 16usize;
    let types = [GemvType::Iq1M, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq3Xxs, GemvType::Iq3S, GemvType::Iq4Xs, GemvType::Q4K];
    // Token t, slot j: expert 0 at j = 0, then 7 distinct others shifted by t.
    let verify = |t: usize| -> Vec<i32> { (0..t * 8).map(|s| if s % 8 == 0 { 0 } else { 1 + ((s % 8 - 1 + s / 8) % (mats - 1)) as i32 }).collect() };
    for ty in types {
        for (n, k) in [(1024usize, 2048usize), (2048, 512)] {
            let raw = random_ggml(&mut rng, ty, mats, n, k);
            let scales: Vec<f32> = (0..mats).map(|e| 0.5 + 0.125 * e as f32).collect();
            let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, mats as u32, &raw, &[], Some(&scales))?;
            for t in [1usize, 2, 3, 4, 5, 8] {
                let ids = verify(t);
                let slots = ids.len();
                let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(slots * k, 1.0))?;
                let dids = DeviceBuffer::from_slice(ctx, &ids)?;
                let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, slots * n)?, DeviceBuffer::<f32>::zeroed(ctx, slots * n)?);
                let (mut y2, mut y3) = (DeviceBuffer::<f32>::zeroed(ctx, slots * n)?, DeviceBuffer::<f32>::zeroed(ctx, slots * n)?);
                g.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &dids)?;
                g.launch_ids_grouped(&stream, &m, &dx, k as u32, &mut y1, &dids)?;
                gm.launch_ids_grouped(&stream, &m, &dx, k as u32, &mut y2, &dids)?;
                gm.launch_ids(&stream, &m, &dx, k as u32, &mut y3, &dids)?;
                stream.synchronize()?;
                let (a, b, c, d) = (y0.to_vec()?, y1.to_vec()?, y2.to_vec()?, y3.to_vec()?);
                let same = a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits());
                let same_mrx = a.iter().zip(&c).chain(a.iter().zip(&d)).all(|(p, q)| p.to_bits() == q.to_bits());
                let nonzero = b.iter().filter(|v| **v != 0.0).count();
                let info = Some(format!("{nonzero} of {} outputs nonzero; grouping {}", b.len(), g.moe_group()));
                let case = format!("{ty:?} n{n} k{k} verify {t} tokens ({slots} slots, expert 0 x{t}): vs launch_ids, bit for bit");
                out.push(exact("astral_gemv_iq grouped", case.clone(), same && g.moe_group() && nonzero > b.len() / 2, info));
                out.push(exact("astral_gemv_iq mrx", case, same_mrx && nonzero > b.len() / 2, None));
            }
            // L1 (v3.0.425, B class): astral_gemv_<iq>_dq takes int8 activations, so it is not bit for bit: relative rms error
            // against launch_ids under 2%, and the quantised token rows read with xdiv 8 give the bits of the replicated rows.
            if gd.iq_dq(&m) {
                for t in [1usize, 2, 3, 4, 5, 8] {
                    let ids = verify(t);
                    let slots = ids.len();
                    let xt = rng.vec_f32(t * k, 1.0);
                    let rep: Vec<f32> = (0..slots).flat_map(|sl| xt[(sl / 8) * k..(sl / 8 + 1) * k].iter().copied()).collect();
                    let (dt, dr) = (DeviceBuffer::from_slice(ctx, &xt)?, DeviceBuffer::from_slice(ctx, &rep)?);
                    let dids = DeviceBuffer::from_slice(ctx, &ids)?;
                    let (mut qt, mut qr) = (QAct::new(ctx, k as u32, t as u32)?, QAct::new(ctx, k as u32, slots as u32)?);
                    gd.quantize(&stream, &dt, k as u32, t as u32, &mut qt)?;
                    gd.quantize(&stream, &dr, k as u32, slots as u32, &mut qr)?;
                    let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, slots * n)?, DeviceBuffer::<f32>::zeroed(ctx, slots * n)?);
                    let mut y2 = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
                    let (mut y3, mut y4) = (DeviceBuffer::<f32>::zeroed(ctx, slots * n)?, DeviceBuffer::<f32>::zeroed(ctx, slots * n)?);
                    g.launch_ids(&stream, &m, &dr, k as u32, &mut y0, &dids)?;
                    gd.launch_ids_dq(&stream, &m, &qt, 8, &mut y1, &dids)?;
                    gd.launch_ids_dq(&stream, &m, &qr, 1, &mut y2, &dids)?;
                    gd3.launch_ids_dq(&stream, &m, &qt, 8, &mut y3, &dids)?;
                    gd3.launch_ids_dq(&stream, &m, &qr, 1, &mut y4, &dids)?;
                    stream.synchronize()?;
                    let (a, b, c) = (y0.to_vec()?, y1.to_vec()?, y2.to_vec()?);
                    let (d3, e3) = (y3.to_vec()?, y4.to_vec()?);
                    let same3 = b.iter().zip(&d3).chain(c.iter().zip(&e3)).all(|(p, q)| p.to_bits() == q.to_bits());
                    if matches!(ty, GemvType::Iq3S | GemvType::Iq3Xxs) {
                        let case3 = format!("{ty:?} n{n} k{k} verify {t} tokens ({slots} slots): dq3 (xdiv 8 and 1) == dq, bit for bit");
                        let name = if matches!(ty, GemvType::Iq3S) { "astral_gemv_iq3_s dq3" } else { "astral_gemv_iq3_xxs dq3" };
                        out.push(exact(name, case3, same3, None));
                    }
                    let same = b.iter().zip(&c).all(|(p, q)| p.to_bits() == q.to_bits());
                    let (num, den) = a.iter().zip(&b).fold((0f64, 0f64), |(nu, de), (p, q)| (nu + f64::from(p - q).powi(2), de + f64::from(*p).powi(2)));
                    let rel = (num / den.max(1e-30)).sqrt();
                    let nonzero = b.iter().filter(|v| **v != 0.0).count();
                    let case = format!("{ty:?} n{n} k{k} verify {t} tokens ({slots} slots): xdiv 8 == replicated rows, rms error vs launch_ids < 2%");
                    out.push(exact("astral_gemv_iq dq", case, same && rel < 0.02 && nonzero > b.len() / 2, Some(format!("relative rms error {rel:.3e}"))));
                    if ty == GemvType::Q4K {
                        let (mut qts, mut qrs) = (QAct::with_sums(ctx, k as u32, t as u32)?, QAct::with_sums(ctx, k as u32, slots as u32)?);
                        gd.quantize(&stream, &dt, k as u32, t as u32, &mut qts)?;
                        gd.quantize(&stream, &dr, k as u32, slots as u32, &mut qrs)?;
                        let (mut ys8, mut ys1) = (DeviceBuffer::<f32>::zeroed(ctx, slots * n)?, DeviceBuffer::<f32>::zeroed(ctx, slots * n)?);
                        gd.launch_ids_dq(&stream, &m, &qts, 8, &mut ys8, &dids)?;
                        gd.launch_ids_dq(&stream, &m, &qrs, 1, &mut ys1, &dids)?;
                        stream.synchronize()?;
                        let (bs, cs) = (ys8.to_vec()?, ys1.to_vec()?);
                        let same_sums = b.iter().zip(&bs).chain(c.iter().zip(&cs)).all(|(p, q)| p.to_bits() == q.to_bits());
                        let case_s = format!("{ty:?} n{n} k{k} verify {t} tokens ({slots} slots): with_sums (xdiv 8 and 1) == null-xs fallback, bit for bit");
                        out.push(exact("astral_gemv_q4_k dq sums", case_s, same_sums, None));
                    }
                }
            }
        }
    }
    // Q4_K odd-bpr edge case (K = 256, bpr = 1): final K-loop iteration has only lanes 0..15 in bounds.
    {
        let (n, k) = (128usize, 256usize);
        let raw = random_ggml(&mut rng, GemvType::Q4K, mats, n, k);
        let scales: Vec<f32> = (0..mats).map(|e| 0.5 + 0.125 * e as f32).collect();
        let m = GemvMatrix::upload(ctx, GemvType::Q4K, n as u32, k as u32, mats as u32, &raw, &[], Some(&scales))?;
        for t in [1usize, 2, 8] {
            let ids = verify(t);
            let slots = ids.len();
            let xt = rng.vec_f32(t * k, 1.0);
            let rep: Vec<f32> = (0..slots).flat_map(|sl| xt[(sl / 8) * k..(sl / 8 + 1) * k].iter().copied()).collect();
            let (dt, dr) = (DeviceBuffer::from_slice(ctx, &xt)?, DeviceBuffer::from_slice(ctx, &rep)?);
            let dids = DeviceBuffer::from_slice(ctx, &ids)?;
            let (mut qt, mut qr) = (QAct::new(ctx, k as u32, t as u32)?, QAct::new(ctx, k as u32, slots as u32)?);
            let (mut qts, mut qrs) = (QAct::with_sums(ctx, k as u32, t as u32)?, QAct::with_sums(ctx, k as u32, slots as u32)?);
            gd.quantize(&stream, &dt, k as u32, t as u32, &mut qt)?;
            gd.quantize(&stream, &dr, k as u32, slots as u32, &mut qr)?;
            gd.quantize(&stream, &dt, k as u32, t as u32, &mut qts)?;
            gd.quantize(&stream, &dr, k as u32, slots as u32, &mut qrs)?;
            let mut y0 = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
            let (mut y1, mut y2) = (DeviceBuffer::<f32>::zeroed(ctx, slots * n)?, DeviceBuffer::<f32>::zeroed(ctx, slots * n)?);
            let (mut ys1, mut ys2) = (DeviceBuffer::<f32>::zeroed(ctx, slots * n)?, DeviceBuffer::<f32>::zeroed(ctx, slots * n)?);
            g.launch_ids(&stream, &m, &dr, k as u32, &mut y0, &dids)?;
            gd.launch_ids_dq(&stream, &m, &qt, 8, &mut y1, &dids)?;
            gd.launch_ids_dq(&stream, &m, &qr, 1, &mut y2, &dids)?;
            gd.launch_ids_dq(&stream, &m, &qts, 8, &mut ys1, &dids)?;
            gd.launch_ids_dq(&stream, &m, &qrs, 1, &mut ys2, &dids)?;
            stream.synchronize()?;
            let (a, b, c, bs, cs) = (y0.to_vec()?, y1.to_vec()?, y2.to_vec()?, ys1.to_vec()?, ys2.to_vec()?);
            let same = b.iter().zip(&c).chain(b.iter().zip(&bs)).chain(c.iter().zip(&cs)).all(|(p, q)| p.to_bits() == q.to_bits());
            let (num, den) = a.iter().zip(&bs).fold((0f64, 0f64), |(nu, de), (p, q)| (nu + f64::from(p - q).powi(2), de + f64::from(*p).powi(2)));
            let rel = (num / den.max(1e-30)).sqrt();
            out.push(exact(
                "astral_gemv_q4_k dq odd bpr",
                format!("Q4K n{n} k{k} (bpr 1) verify {t} tokens ({slots} slots): with_sums == null-xs fallback, rms < 2%"),
                same && rel < 0.02,
                Some(format!("relative rms error {rel:.3e}")),
            ));
        }
    }
    // Sum-plane parity for router_fused and swiglu_q8 producers.
    {
        use astral_kernels::qwen::QwenOps;
        use astral_kernels::qwen4::Qwen4Ops;
        let mut q4 = Qwen4Ops::new(&reg)?;
        q4.set_fast_small(true);
        let qw = QwenOps::new(&reg)?;
        let (e, kd, top) = (128usize, 2048usize, 8usize);
        let raw_r = random_ggml(&mut rng, GemvType::Bf16, 1, e, kd);
        let mr = GemvMatrix::upload(ctx, GemvType::Bf16, e as u32, kd as u32, 1, &raw_r, &[], None)?;
        let mut cnt = DeviceBuffer::<u32>::zeroed(ctx, 1)?;
        for nt in [1usize, 8] {
            let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * kd, 1.0))?;
            let (mut lg, mut id, mut wt) = (DeviceBuffer::<f32>::zeroed(ctx, nt * e)?, DeviceBuffer::<i32>::zeroed(ctx, nt * top)?, DeviceBuffer::<f32>::zeroed(ctx, nt * top)?);
            let (mut qa, mut qb) = (QAct::with_sums(ctx, kd as u32, nt as u32)?, QAct::with_sums(ctx, kd as u32, nt as u32)?);
            gd.quantize(&stream, &dx, kd as u32, nt as u32, &mut qa)?;
            q4.router_fused(&stream, &mr, &dx, &mut lg, top as u32, true, &mut id, &mut wt, nt as u32, &mut cnt, Some(&mut qb))?;
            stream.synchronize()?;
            let (sa, sb) = (qa.sums_to_host()?.unwrap_or_default(), qb.sums_to_host()?.unwrap_or_default());
            let same = sa.len() == nt * (kd / 16) && sa.iter().zip(&sb).all(|(p, q)| p.to_bits() == q.to_bits());
            out.push(exact("router_fused q4_k sums", format!("{e} experts x {kd}, {nt} tokens: sum plane == Gemv::quantize, bit for bit"), same, None));
        }
        let (inter, slots) = (512usize, 16usize);
        let gu = DeviceBuffer::from_slice(ctx, &rng.vec_f32(slots * 2 * inter, 1.0))?;
        let (mut qa, mut qb) = (QAct::with_sums(ctx, inter as u32, slots as u32)?, QAct::new(ctx, inter as u32, slots as u32)?);
        qw.swiglu_q8(&stream, &gu, 2 * inter, &mut qa, slots as u32)?;
        qw.swiglu_q8(&stream, &gu, 2 * inter, &mut qb, slots as u32)?;
        let raw_d = random_ggml(&mut rng, GemvType::Q4K, mats, 128, inter);
        let md = GemvMatrix::upload(ctx, GemvType::Q4K, 128, inter as u32, mats as u32, &raw_d, &[], None)?;
        let dids = DeviceBuffer::from_slice(ctx, &verify(2))?;
        let (mut ya, mut yb) = (DeviceBuffer::<f32>::zeroed(ctx, slots * 128)?, DeviceBuffer::<f32>::zeroed(ctx, slots * 128)?);
        gd.launch_ids_dq(&stream, &md, &qa, 1, &mut ya, &dids)?;
        gd.launch_ids_dq(&stream, &md, &qb, 1, &mut yb, &dids)?;
        stream.synchronize()?;
        let (q_host, d_host) = qa.to_host()?;
        let sums = qa.sums_to_host()?.unwrap_or_default();
        let cpu_sums: Vec<f32> = q_host.as_chunks::<16>().0.iter().enumerate().map(|(u, ch)| d_host[u / 2] * ch.iter().map(|&v| i32::from(v)).sum::<i32>() as f32).collect();
        let sums_ok = sums.len() == cpu_sums.len() && sums.iter().zip(&cpu_sums).all(|(p, q)| p.to_bits() == q.to_bits());
        let gemv_ok = ya.to_vec()?.iter().zip(&yb.to_vec()?).all(|(p, q)| p.to_bits() == q.to_bits());
        out.push(exact("swiglu_q8 q4_k sums", format!("inter {inter}, {slots} slots: sum plane == CPU d*sum16 and Q4K dq == null-xs fallback, bit for bit"), sums_ok && gemv_ok, None));
    }
    Ok(())
}
