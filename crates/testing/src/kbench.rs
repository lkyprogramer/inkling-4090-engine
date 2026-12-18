// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Single-kernel micro-benchmarks, small enough to run under Nsight Compute.

use crate::Rng;
use astral_core::Result;
use astral_gpu::{Context, DeviceBuffer, Event, Stream};
use astral_kernels::ops::{GemmMxfp4MmaF32, Gemv, GemvMatrix, GemvMxfp4F32, GemvType, QAct, QItem, QITEM_ROWS};
use astral_kernels::KernelRegistry;
use std::sync::Arc;
use std::time::Instant;

pub struct KbenchResult {
    pub us_per_call: f64,
    pub weight_gbps: f64,
}

/// Times the MXFP4 GEMV on random weights (300 ms warm-up, then `iters` timed calls).
pub fn gemv_mxfp4(ctx: &Arc<Context>, n: usize, k: usize, b: usize, iters: u32) -> Result<KbenchResult> {
    let reg = KernelRegistry::load(ctx)?;
    let gemv = GemvMxfp4F32::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(7);
    let blocks: Vec<u8> = (0..n * k / 32 * 17).map(|i| if i % 17 == 0 { 120 + (rng.next_u64() % 15) as u8 } else { rng.next_u64() as u8 }).collect();
    let (qs, es) = astral_quant::repack_mxfp4(&blocks)?;
    let bytes = (qs.len() + es.len()) as f64;
    let dqs = DeviceBuffer::from_slice(ctx, &qs)?;
    let des = DeviceBuffer::from_slice(ctx, &es)?;
    let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(b * k, 1.0))?;
    let mut dy = DeviceBuffer::<f32>::zeroed(ctx, b * n)?;
    let run = |dy: &mut DeviceBuffer<f32>| gemv.launch(&stream, &dqs, &des, &dx, dy, n as u32, k as u32, b as u32);
    let t = Instant::now();
    while t.elapsed().as_millis() < 300 {
        run(&mut dy)?;
        stream.synchronize()?;
    }
    let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
    e0.record(&stream)?;
    for _ in 0..iters.max(1) {
        run(&mut dy)?;
    }
    e1.record(&stream)?;
    e1.synchronize()?;
    let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters.max(1) as f64;
    Ok(KbenchResult { us_per_call: us, weight_gbps: bytes / (us * 1e-6) / 1e9 })
}

/// Times the tensor-core MXFP4 kernel (same protocol as [`gemv_mxfp4`]).
pub fn gemm_mxfp4_mma(ctx: &Arc<Context>, n: usize, k: usize, b: usize, iters: u32, f16_x: bool) -> Result<KbenchResult> {
    let reg = KernelRegistry::load(ctx)?;
    let mma = GemmMxfp4MmaF32::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(7);
    let blocks: Vec<u8> = (0..n * k / 32 * 17).map(|i| if i % 17 == 0 { 120 + (rng.next_u64() % 15) as u8 } else { rng.next_u64() as u8 }).collect();
    let (q, sc) = astral_quant::repack_mxfp4_mma(&blocks, n, k)?;
    let bytes = (q.len() + sc.len()) as f64;
    let (dq, ds) = (DeviceBuffer::from_slice(ctx, &q)?, DeviceBuffer::from_slice(ctx, &sc)?);
    let xf = rng.vec_f32(b * k, 1.0);
    let dx = DeviceBuffer::from_slice(ctx, &xf)?;
    let dxh = DeviceBuffer::from_slice(ctx, &xf.iter().map(|&v| astral_quant::f32_to_f16(v)).collect::<Vec<u16>>())?;
    let mut dy = DeviceBuffer::<f32>::zeroed(ctx, b * n)?;
    let run = |dy: &mut DeviceBuffer<f32>| {
        if f16_x {
            mma.launch_f16(&stream, &dq, &ds, &dxh, dy, n as u32, k as u32, b as u32)
        } else {
            mma.launch(&stream, &dq, &ds, &dx, dy, n as u32, k as u32, b as u32)
        }
    };
    let t = Instant::now();
    while t.elapsed().as_millis() < 300 {
        run(&mut dy)?;
        stream.synchronize()?;
    }
    let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
    e0.record(&stream)?;
    for _ in 0..iters.max(1) {
        run(&mut dy)?;
    }
    e1.record(&stream)?;
    e1.synchronize()?;
    let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters.max(1) as f64;
    Ok(KbenchResult { us_per_call: us, weight_gbps: bytes / (us * 1e-6) / 1e9 })
}

/// K25: the decode NVFP4 expert GEMM, [`Gemv::launch_items`] (baseline) against
/// [`Gemv::launch_items1`] (candidate), with one row per item as in decode.
pub struct ItemsBench {
    /// Microseconds per call, one entry per round (arms alternate their order every round).
    pub base_us: Vec<f64>,
    pub cand_us: Vec<f64>,
    /// Weight bytes one call reads (8 experts of n x k NVFP4: values and scales).
    pub call_bytes: f64,
    /// Candidate output equal to the baseline bit for bit on every route.
    pub bitwise_equal: bool,
    /// Largest |y - reference| / sum |w x| of the baseline on the checked routes.
    pub err_base: f64,
    /// The same for the wrong-layout control (value nibbles swapped); must be large.
    pub err_wrong: f64,
}

/// Real layout: GGUF NVFP4 blocks (random UE4M3 scales 0x30..0x3f and nibbles) through the
/// loader's `repack_nvfp4` into 128 experts of `n x k`; activations quantised on the device.
/// 16 disjoint routes of 8 experts are cycled so a route's 8 experts are not in L2 when they
/// are read again (the 8 of one call fit in L2, all 128 do not). Item j reads activation row
/// min(j, x_rows - 1) (x_rows 1: gate_up, 8: down) and writes output row j. The f64 reference
/// covers every row of 2 routes.
pub fn nvfp4_items(ctx: &Arc<Context>, n: usize, k: usize, x_rows: usize, iters: u32, rounds: u32) -> Result<ItemsBench> {
    const MATS: usize = 128;
    const USED: usize = 8;
    let reg = KernelRegistry::load(ctx)?;
    let gemv = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(25);
    let nb = k / 64;
    let blocks: Vec<u8> = (0..MATS * n * nb)
        .flat_map(|_| {
            let mut b: Vec<u8> = (0..4).map(|_| 0x30 + (rng.next_u64() % 16) as u8).collect();
            b.extend((0..32).map(|_| rng.next_u64() as u8));
            b
        })
        .collect();
    let (qs, aux) = astral_quant::repack_nvfp4(&blocks)?;
    let mat_scale: Vec<f32> = (0..MATS).map(|_| 0.5 + (rng.next_u64() % 1000) as f32 / 1000.0).collect();
    let m = GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, MATS as u32, &qs, &aux, Some(&mat_scale))?;
    let bad: Vec<u8> = qs.iter().map(|b| b.rotate_left(4)).collect();
    let m_bad = GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, MATS as u32, &bad, &aux, Some(&mat_scale))?;
    drop((qs, aux, bad));
    let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(x_rows * k, 1.0))?;
    let mut qa = QAct::new(ctx, k as u32, x_rows as u32)?;
    gemv.quantize(&stream, &dx, k as u32, x_rows as u32, &mut qa)?;
    stream.synchronize()?;
    let (xq, xd) = qa.to_host()?;
    let mut perm: Vec<u32> = (0..MATS as u32).collect();
    for i in (1..MATS).rev() {
        perm.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
    let routes: Vec<Vec<QItem>> = (0..MATS / USED)
        .map(|r| {
            (0..USED)
                .map(|j| {
                    let (mut xi, mut yi) = ([0u32; QITEM_ROWS], [0u32; QITEM_ROWS]);
                    xi[0] = j.min(x_rows - 1) as u32;
                    yi[0] = j as u32;
                    QItem { e: perm[r * USED + j], n: 1, xi, yi }
                })
                .collect()
        })
        .collect();
    let ditems = routes.iter().map(|r| DeviceBuffer::from_slice(ctx, &QItem::words(r))).collect::<Result<Vec<_>>>()?;
    let mut y0 = DeviceBuffer::<f32>::zeroed(ctx, USED * n)?;
    let mut y1 = DeviceBuffer::<f32>::zeroed(ctx, USED * n)?;
    let (xr, yr, ni) = (x_rows as u32, USED as u32, USED as u32);
    let reference = |route: &[QItem], y: &[f32]| -> f64 {
        let mut worst = 0.0f64;
        let mut w = [0f32; 64];
        for (j, it) in route.iter().enumerate() {
            let (e, row_x) = (it.e as usize, it.xi[0] as usize);
            for row in 0..n {
                let (mut s, mut a) = (0f64, 0f64);
                for b in 0..nb {
                    let o = ((e * n + row) * nb + b) * 36;
                    astral_quant::dequant_nvfp4(&blocks[o..o + 36], &mut w);
                    for (t, wv) in w.iter().enumerate() {
                        let c = b * 64 + t;
                        let xv = xq[row_x * k + c] as f64 * xd[row_x * (k / 32) + c / 32] as f64;
                        s += *wv as f64 * xv;
                        a += (*wv as f64 * xv).abs();
                    }
                }
                let r = s * mat_scale[e] as f64;
                let err = (y[j * n + row] as f64 - r).abs() / (a * mat_scale[e] as f64).max(1e-30);
                worst = worst.max(err);
            }
        }
        worst
    };
    let (mut equal, mut err_base, mut err_wrong) = (true, 0f64, 0f64);
    for (r, it) in ditems.iter().enumerate() {
        gemv.launch_items(&stream, &m, &qa, xr, &mut y0, yr, it, ni)?;
        gemv.launch_items1(&stream, &m, &qa, xr, &mut y1, yr, it, ni)?;
        stream.synchronize()?;
        let (a, b) = (y0.to_vec()?, y1.to_vec()?);
        equal &= a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits());
        if r < 2 {
            err_base = err_base.max(reference(&routes[r], &a));
            gemv.launch_items(&stream, &m_bad, &qa, xr, &mut y0, yr, it, ni)?;
            stream.synchronize()?;
            err_wrong = err_wrong.max(reference(&routes[r], &y0.to_vec()?));
        }
    }
    let t = Instant::now();
    let mut i = 0usize;
    while t.elapsed().as_millis() < 300 {
        gemv.launch_items(&stream, &m, &qa, xr, &mut y0, yr, &ditems[i % ditems.len()], ni)?;
        gemv.launch_items1(&stream, &m, &qa, xr, &mut y1, yr, &ditems[(i + 7) % ditems.len()], ni)?;
        stream.synchronize()?;
        i += 1;
    }
    let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
    let (mut base_us, mut cand_us) = (Vec::new(), Vec::new());
    for round in 0..rounds.max(1) {
        for arm in [round % 2, 1 - round % 2] {
            e0.record(&stream)?;
            for i in 0..iters.max(1) as usize {
                let it = &ditems[i % ditems.len()];
                if arm == 0 {
                    gemv.launch_items(&stream, &m, &qa, xr, &mut y0, yr, it, ni)?;
                } else {
                    gemv.launch_items1(&stream, &m, &qa, xr, &mut y1, yr, it, ni)?;
                }
            }
            e1.record(&stream)?;
            e1.synchronize()?;
            let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters.max(1) as f64;
            if arm == 0 {
                base_us.push(us)
            } else {
                cand_us.push(us)
            }
        }
    }
    let call_bytes = (USED * n * k) as f64 * (0.5 + 1.0 / 16.0);
    Ok(ItemsBench { base_us, cand_us, call_bytes, bitwise_equal: equal, err_base, err_wrong })
}

/// PW-04 result: the shared-matrix BF16 kernel against the warp-per-row kernel.
pub struct SharedBench {
    pub bitwise_equal: bool,
    pub nonzero: usize,
    pub base_us: Vec<f64>,
    pub cand_us: Vec<f64>,
    pub weight_bytes: f64,
}

/// PW-04: `slots` rows through one BF16 `n x k` matrix (the Qwen4 LM head is 248320 x 2048, 1 GB, far past L2):
/// the launch-invariant warp-per-row kernel against the shared-matrix kernel with `rows` slots per warp. Checks
/// the outputs bit for bit, warms up for 300 ms, then times `rounds` rounds of `iters` calls per arm, the arms
/// alternating which goes first.
pub fn bf16_shared(ctx: &Arc<Context>, n: usize, k: usize, slots: usize, rows: u32, iters: u32, rounds: u32) -> Result<SharedBench> {
    let reg = KernelRegistry::load(ctx)?;
    let mut base = Gemv::new(&reg)?;
    base.set_launch_invariant(true);
    base.set_shared_rows(1, 0)?;
    let mut cand = Gemv::new(&reg)?;
    cand.set_launch_invariant(true);
    cand.set_shared_rows(rows, 0)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x9404);
    // Random BF16 of magnitude 2^-7 .. 2^-3 and either sign, built as bits (no f32 copy of the matrix).
    let raw: Vec<u8> = (0..n * k)
        .flat_map(|_| {
            let r = rng.next_u64();
            ((((r & 1) << 15) | ((120 + (r >> 1) % 5) << 7) | ((r >> 8) & 0x7f)) as u16).to_le_bytes()
        })
        .collect();
    let m = GemvMatrix::upload(ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], None)?;
    let weight_bytes = raw.len() as f64;
    drop(raw);
    let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(slots * k, 1.0))?;
    let ids = DeviceBuffer::from_slice(ctx, &vec![0i32; slots])?;
    let mut y0 = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
    let mut y1 = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
    base.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &ids)?;
    cand.launch_ids(&stream, &m, &dx, k as u32, &mut y1, &ids)?;
    stream.synchronize()?;
    let (a, b) = (y0.to_vec()?, y1.to_vec()?);
    let bitwise_equal = a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits());
    let nonzero = b.iter().filter(|v| **v != 0.0).count();
    let t = Instant::now();
    while t.elapsed().as_millis() < 300 {
        base.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &ids)?;
        cand.launch_ids(&stream, &m, &dx, k as u32, &mut y1, &ids)?;
        stream.synchronize()?;
    }
    let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
    let (mut base_us, mut cand_us) = (Vec::new(), Vec::new());
    for round in 0..rounds.max(1) {
        for arm in [round % 2, 1 - round % 2] {
            e0.record(&stream)?;
            for _ in 0..iters.max(1) {
                if arm == 0 {
                    base.launch_ids(&stream, &m, &dx, k as u32, &mut y0, &ids)?;
                } else {
                    cand.launch_ids(&stream, &m, &dx, k as u32, &mut y1, &ids)?;
                }
            }
            e1.record(&stream)?;
            e1.synchronize()?;
            let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters.max(1) as f64;
            if arm == 0 {
                base_us.push(us);
            } else {
                cand_us.push(us);
            }
        }
    }
    Ok(SharedBench { bitwise_equal, nonzero, base_us, cand_us, weight_bytes })
}
