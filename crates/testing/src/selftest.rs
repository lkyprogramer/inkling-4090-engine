// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! GPU self-test (spec 08 L2/L3): each kernel against its CPU reference, the CPU and
//! CUDA backends on identical code, the VMM arena, and CUDA-graph replay vs eager.

use crate::{compare, ErrorStats, Rng};
use astral_core::{AstralError, Result};
use astral_gpu::{BlockPool, Context, DevMut, DeviceBuffer, Event, PinnedBuffer, Stream, VirtualRange};
use astral_kernels::backend::{rmsnorm_chain, CpuBackend, CudaBackend};
use astral_kernels::ops::{GemmMxfp4MmaF32, Gemv, GemvMatrix, GemvMxfp4F32, GemvType, QAct, RmsNormF32};
use astral_kernels::{reference, KernelRegistry};
use astral_mem::{GpuArena, SlabPool};
use serde::Serialize;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct CaseResult {
    pub kernel: &'static str,
    pub case: String,
    pub error: ErrorStats,
    pub tolerance: f64,
    pub pass: bool,
    /// Free-form measurement attached to the case (e.g. timings).
    pub info: Option<String>,
}

/// RMSNorm f32 tolerance: f32 accumulation + rsqrtf vs f64 reference.
const RMSNORM_TOL: f64 = 2e-5;
/// 48 chained norms compound rounding; still far below any model-level effect.
const CHAIN_TOL: f64 = 2e-4;

fn exact(kernel: &'static str, case: String, pass: bool, info: Option<String>) -> CaseResult {
    let error = ErrorStats { max_abs: if pass { 0.0 } else { f64::INFINITY }, max_scaled: if pass { 0.0 } else { f64::INFINITY }, worst_index: 0 };
    CaseResult { kernel, case, error, tolerance: 0.0, pass, info }
}

/// A group of cases, named after its function.
type Group = (&'static str, fn(&Arc<Context>, &mut Vec<CaseResult>) -> Result<()>);

const GROUPS: [Group; 65] = [
    ("rmsnorm", rmsnorm_cases),
    ("backend", backend_cases),
    ("arena", arena_cases),
    ("bump", bump_cases),
    ("block_pool", block_pool_cases),
    ("prefix_copy", prefix_copy_cases),
    ("graph", graph_cases),
    ("mxfp4", mxfp4_cases),
    ("mxfp4_mma", mxfp4_mma_cases),
    ("gemv", gemv_cases),
    ("gemv_launch", gemv_launch_cases),
    ("gemv_st", gemv_st_cases),
    ("gemv_shared", gemv_shared_cases),
    ("items1", items1_cases),
    ("split_k", split_k_cases),
    ("q8_mma4", q8_mma4_cases),
    ("q8_s8_l", q8_s8_l_cases),
    ("q8_s8_b128", q8_s8_b128_cases),
    ("bf16_m", bf16_m_cases),
    ("gdn_c8", gdn_c8_cases),
    ("hc_mix2", hc_mix2_cases),
    ("hc_lazy", hc_lazy_cases),
    ("preq", preq_cases),
    ("iq_swq", iq_swq_cases),
    ("iq_t256", iq_t256_cases),
    ("comb_inj", comb_inj_cases),
    ("router_fused", router_fused_cases),
    ("head_tc", head_tc_cases),
    ("head_split", head_split_cases),
    ("q6_dense", q6_dense_cases),
    ("bf16_mma", bf16_mma_cases),
    ("qx_share", qx_share_cases),
    ("mix_q", mix_q_cases),
    ("pf_bf16s", pf_bf16s_cases),
    ("pinned", pinned_cases),
    ("ctrl_rms_q8", ctrl_rms_q8_cases),
    ("f16acc", f16acc_cases),
    ("sample", sample_cases),
    ("df2_select", df2_select_cases),
    ("dsp_commit", dsp_commit_cases),
    ("q4_argmax", q4_argmax_cases),
    ("q4_moe_group", q4_moe_group_cases),
    ("q4_moe_sort", q4_moe_sort_cases),
    ("q4_p1", q4_p1_cases),
    ("q4_iq", q4_iq_cases),
    ("q4_iq_group", q4_iq_group_cases),
    ("q4_iq_mma", q4_iq_mma_cases),
    ("q4_iq_s8", q4_iq_s8_cases),
    ("q4_iq_lb", q4_iq_lb_cases),
    ("q4_hc_mix_mt", q4_hc_mix_mt_cases),
    ("q4_hc_mix_tc", q4_hc_mix_tc_cases),
    ("q4_draft_attn2", q4_draft_attn2_cases),
    ("q4_hc_tile", q4_hc_tile_cases),
    ("q4_idx_rows", q4_idx_rows_cases),
    ("q4_idx_k16", q4_idx_k16_cases),
    ("q4_topk2", q4_topk2_cases),
    ("q4_idx_g", q4_idx_g_cases),
    ("q4_idx_mma2", q4_idx_mma2_cases),
    ("q4_sparse_group", q4_sparse_group_cases),
    ("q4_kv8", q4_kv8_cases),
    ("q4_rows_idx_fuse", q4_rows_idx_fuse_cases),
    ("q4_rows_gdn_fuse", q4_rows_gdn_fuse_cases),
    ("q4_rows_attn_fuse", q4_rows_attn_fuse_cases),
    ("q4_rows_draft_tc", q4_rows_draft_tc_cases),
    ("q4_rows_draft_fuse", q4_rows_draft_fuse_cases),
];

/// Runs every group, or those `ASTRAL_SELFTEST_ONLY` names (separated by commas): all of them need more device memory than a
/// running server leaves. An unknown name is an error, so a filter never passes by running nothing.
pub fn run(ctx: &Arc<Context>) -> Result<Vec<CaseResult>> {
    let only = astral_core::settings::var("ASTRAL_SELFTEST_ONLY").ok();
    let only: Option<Vec<&str>> = only.as_deref().map(|o| o.split(',').map(str::trim).collect());
    if let Some(name) = only.iter().flatten().find(|o| !GROUPS.iter().any(|g| g.0 == **o)) {
        let known: Vec<&str> = GROUPS.iter().map(|g| g.0).collect();
        return Err(AstralError::Invalid(format!("ASTRAL_SELFTEST_ONLY: no group {name:?} (known: {})", known.join(", "))));
    }
    let mut out = Vec::new();
    for (name, cases) in GROUPS {
        if only.as_ref().is_none_or(|o| o.contains(&name)) {
            cases(ctx, &mut out)?;
        }
    }
    Ok(out)
}

/// FP8 E4M3 (bias 7, no infinities, S.1111.111 is NaN) to f32.
fn e4m3(b: u8) -> f32 {
    let (e, m) = (i32::from((b >> 3) & 15), f32::from(b & 7));
    let v = if e == 0 {
        m * 2f32.powi(-9)
    } else if e == 15 && b & 7 == 7 {
        f32::NAN
    } else {
        (8.0 + m) * 2f32.powi(e - 10)
    };
    if b & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// M4-D: `Qwen4Ops::attn_sparse8` through `astral_q4_attn_sparse8_g` against `astral_q4_attn_sparse8`, bit for bit (the
/// outputs and the split workspace): random e4m3 bytes (no NaN) and scales, every query's kept blocks as `idx_select`
/// leaves them (all blocks while they number at most K, else K distinct ones), c 4. Qwen4's 16 heads on 2 KV heads at
/// 9 and 70 queries (block splits, tails, queries that keep fewer than K), 8 heads on 2 KV heads, and 8 queries (not
/// taken: both runs use astral_q4_attn_sparse8).
fn q4_sparse_group_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::{sparse_max_splits, sparse_workspace, Qwen4Ops, Q4_HD};
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x4D);
    let hd = Q4_HD as usize;
    // (heads, kv heads, K, queries, first position)
    let cases: [(u32, u32, u32, u32, i32); 5] = [(16, 2, 64, 9, 3001), (16, 2, 512, 70, 2030), (16, 2, 32, 70, 60), (8, 2, 48, 33, 900), (16, 2, 64, 8, 3001)];
    for (heads, kvh, k, nt, pos0) in cases {
        let (c, cap) = (4u32, 4096u32);
        let rows = (cap * kvh) as usize;
        let (mut kb, mut vb) = (vec![0u8; rows * hd], vec![0u8; rows * hd]);
        for b in kb.iter_mut().chain(vb.iter_mut()) {
            let x = rng.next_u64() as u8;
            *b = if x & 0x7f == 0x7f { x ^ 1 } else { x };
        }
        let ks: Vec<f32> = (0..rows).map(|_| 0.001 + rng.unit_f32().abs() * 0.01).collect();
        let vs: Vec<f32> = (0..rows).map(|_| 0.001 + rng.unit_f32().abs() * 0.01).collect();
        let (mut kept, mut nkept) = (Vec::with_capacity((nt * k) as usize), Vec::with_capacity(nt as usize));
        for t in 0..nt {
            let nb = (pos0 as u32 + t + 1) / c;
            let mut row: Vec<i32> = if nb <= k { (0..nb as i32).collect() } else { Vec::with_capacity(k as usize) };
            while row.len() < k.min(nb) as usize {
                let b = (rng.next_u64() % u64::from(nb)) as i32;
                if !row.contains(&b) {
                    row.push(b);
                }
            }
            row.sort_unstable();
            nkept.push(row.len() as i32);
            row.resize(k as usize, -1);
            kept.extend(row);
        }
        let qlen = (nt * heads) as usize * hd;
        let dq = DeviceBuffer::from_slice(ctx, &rng.vec_f32(qlen, 1.0))?;
        let (dk8, dv8) = (DeviceBuffer::from_slice(ctx, &kb)?, DeviceBuffer::from_slice(ctx, &vb)?);
        let (dks, dvs) = (DeviceBuffer::from_slice(ctx, &ks)?, DeviceBuffer::from_slice(ctx, &vs)?);
        let (dkept, dn, dpos) = (DeviceBuffer::from_slice(ctx, &kept)?, DeviceBuffer::from_slice(ctx, &nkept)?, DeviceBuffer::from_slice(ctx, &[pos0])?);
        let mut run = |group: bool| -> Result<(Vec<f32>, Vec<f32>)> {
            q4.set_sparse_group(group);
            let mut work = DeviceBuffer::<f32>::zeroed(ctx, sparse_workspace(nt, heads, sparse_max_splits(k)))?;
            let mut o = DeviceBuffer::<f32>::zeroed(ctx, qlen)?;
            q4.attn_sparse8(&stream, &dq, &dk8, &dv8, &dks, &dvs, &mut work, &mut o, &dkept, &dn, k, &dpos, heads, kvh, c, cap, nt)?;
            stream.synchronize()?;
            Ok((o.to_vec()?, work.to_vec()?))
        };
        let (a, b) = (run(false)?, run(true)?);
        let same = a.0.iter().zip(&b.0).all(|(x, y)| x.to_bits() == y.to_bits()) && a.1.iter().zip(&b.1).all(|(x, y)| x.to_bits() == y.to_bits());
        let nz = b.0.iter().filter(|v| **v != 0.0).count();
        let case = format!("{heads} heads on {kvh} KV heads, K {k}, {nt} queries from {pos0}: vs astral_q4_attn_sparse8, bit for bit");
        out.push(exact("astral_q4_attn_sparse8_g", case, same && nz > b.0.len() / 2, Some(format!("{nz} of {} outputs nonzero", b.0.len()))));
        // Q4-21: the tensor-core path with ns splits per block (online softmax) against one split per block.
        if nt > 16 {
            let mut mma = |ns: u32, kv1: bool, vt: u8| -> Result<(Vec<f32>, f64)> {
                q4.set_attn_kv1(kv1);
                q4.set_attn_vt(vt);
                q4.set_attn_mma(true, ns);
                let mut work = DeviceBuffer::<f32>::zeroed(ctx, sparse_workspace(nt, heads, sparse_max_splits(k)))?;
                let mut o = DeviceBuffer::<f32>::zeroed(ctx, qlen)?;
                q4.attn_sparse8(&stream, &dq, &dk8, &dv8, &dks, &dvs, &mut work, &mut o, &dkept, &dn, k, &dpos, heads, kvh, c, cap, nt)?;
                stream.synchronize()?;
                let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
                e0.record(&stream)?;
                for _ in 0..20 {
                    q4.attn_sparse8(&stream, &dq, &dk8, &dv8, &dks, &dvs, &mut work, &mut o, &dkept, &dn, k, &dpos, heads, kvh, c, cap, nt)?;
                }
                e1.record(&stream)?;
                stream.synchronize()?;
                Ok((o.to_vec()?, f64::from(e0.elapsed_ms(&e1)?) * 50.0))
            };
            let base = mma(1, false, 0)?;
            for ns in [4u32, 8] {
                let r = mma(ns, false, 0)?;
                // Q4-21 ASTRAL_Q4_ATTN_KV1: one shared K / V buffer, bit for bit _g.
                let r1 = mma(ns, true, 0)?;
                // Q4-21 ASTRAL_Q4_ATTN_VT: query fragments and the V transpose in registers, bit for bit _g1.
                // ASTRAL_Q4_ATTN_VT=2: and the V loads issued before QK; =3: permuted K dims / V slots, 32-bit fragment loads.
                for (vt, name) in [(1u8, "astral_q4_attn_sparse8_mma_g1t"), (2, "astral_q4_attn_sparse8_mma_g1p"), (3, "astral_q4_attn_sparse8_mma_g1u")] {
                    let rt = mma(ns, true, vt)?;
                    let same_t = rt.0.len() == r1.0.len() && rt.0.iter().zip(&r1.0).all(|(x, y)| x.to_bits() == y.to_bits());
                    out.push(exact(
                        name,
                        format!("{heads} heads on {kvh} KV heads, K {k}, {nt} queries from {pos0}, {ns} splits per block: bit for bit astral_q4_attn_sparse8_mma_g1"),
                        same_t,
                        Some(format!("{:.1} us vs _g1 {:.1} us", rt.1, r1.1)),
                    ));
                }
                // Diagnostic timing only (results not checked): g1u without QK / without PV.
                let (dq, dp, du) = (mma(ns, true, 8)?, mma(ns, true, 9)?, mma(ns, true, 3)?);
                out.push(exact(
                    "diag_attn_g1u_phases",
                    format!("{heads} heads on {kvh} KV heads, K {k}, {nt} queries from {pos0}, {ns} splits per block: timing only"),
                    true,
                    Some(format!("g1u {:.1} us, without QK {:.1} us, without PV {:.1} us", du.1, dq.1, dp.1)),
                ));
                let same1 = r1.0.len() == r.0.len() && r1.0.iter().zip(&r.0).all(|(x, y)| x.to_bits() == y.to_bits());
                out.push(exact(
                    "astral_q4_attn_sparse8_mma_g1",
                    format!("{heads} heads on {kvh} KV heads, K {k}, {nt} queries from {pos0}, {ns} splits per block: bit for bit astral_q4_attn_sparse8_mma_g"),
                    same1,
                    Some(format!("{:.1} us vs _g {:.1} us", r1.1, r.1)),
                ));
                let error = compare(&r.0, &base.0);
                out.push(CaseResult {
                    kernel: "astral_q4_attn_sparse8_mma_g",
                    case: format!("{heads} heads on {kvh} KV heads, K {k}, {nt} queries from {pos0}, {ns} splits per block: vs astral_q4_attn_sparse8_mma"),
                    pass: error.max_scaled <= 5e-3,
                    error,
                    tolerance: 5e-3,
                    info: Some(format!("{:.1} us vs {:.1} us", r.1, base.1)),
                });
            }
            q4.set_attn_mma(false, 1);
            q4.set_attn_kv1(false);
            q4.set_attn_vt(0);
        }
    }
    q4.set_sparse_group(true);
    Ok(())
}

/// Q4-17b: FP8 QSA K / V at Qwen4's shape (16 heads, 2 kv heads, 256 dims, blocks of 4).
/// - `astral_q4_attn_sparse8` against `astral_q4_attn_sparse` bit for bit: random e4m3 bytes (no NaN) with power-of-two
///   scales, so the f16 cache holds exactly the same values; 3 queries, one with fewer kept blocks than K.
/// - `astral_q4_attn_prep8` against `astral_qw_attn_prep`: q and gate bit for bit; every K / V row within e4m3 rounding
///   of the f16 row (half an e4m3 step: 1/16 relative, scale / 1024 absolute), its scale amax / 448, a zero row stored
///   as zero bytes with scale 0, and a row far above 448 kept unsaturated.
fn q4_kv8_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::{sparse_max_splits, sparse_workspace, Qwen4Ops, Q4_HD};
    let reg = KernelRegistry::load(ctx)?;
    let q4 = Qwen4Ops::new(&reg)?;
    let qw = astral_kernels::qwen::QwenOps::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x17B);
    let hd = Q4_HD as usize;
    let (heads, kvh) = (16u32, 2u32);
    {
        let (c, cap, k, nt, pos0) = (4u32, 1024u32, 32u32, 3u32, 700i32);
        let rows = (cap * kvh) as usize;
        let (mut kb, mut vb) = (vec![0u8; rows * hd], vec![0u8; rows * hd]);
        for b in kb.iter_mut().chain(vb.iter_mut()) {
            let x = rng.next_u64() as u8;
            *b = if x & 0x7f == 0x7f { x ^ 1 } else { x };
        }
        let mut pow2 = || -> Vec<f32> { (0..rows).map(|_| 2f32.powi((rng.next_u64() % 8) as i32 - 6)).collect() };
        let (ks, vs) = (pow2(), pow2());
        let f16 = |b: &[u8], s: &[f32]| -> Vec<u16> { b.iter().enumerate().map(|(i, &x)| astral_quant::f32_to_f16(e4m3(x) * s[i / hd])).collect() };
        let (kh, vh) = (f16(&kb, &ks), f16(&vb, &vs));
        let nb = (pos0 as u32 + 1) / c;
        let mut kept: Vec<i32> = Vec::with_capacity((nt * k) as usize);
        for _ in 0..nt {
            let mut row: Vec<i32> = Vec::with_capacity(k as usize);
            while row.len() < k as usize {
                let b = (rng.next_u64() % u64::from(nb)) as i32;
                if !row.contains(&b) {
                    row.push(b);
                }
            }
            kept.extend(row);
        }
        let nkept = [k as i32, 20, k as i32];
        let qlen = (nt * heads) as usize * hd;
        let dq = DeviceBuffer::from_slice(ctx, &rng.vec_f32(qlen, 1.0))?;
        let (dk, dv) = (DeviceBuffer::from_slice(ctx, &kh)?, DeviceBuffer::from_slice(ctx, &vh)?);
        let (dk8, dv8) = (DeviceBuffer::from_slice(ctx, &kb)?, DeviceBuffer::from_slice(ctx, &vb)?);
        let (dks, dvs) = (DeviceBuffer::from_slice(ctx, &ks)?, DeviceBuffer::from_slice(ctx, &vs)?);
        let (dkept, dn, dpos) = (DeviceBuffer::from_slice(ctx, &kept)?, DeviceBuffer::from_slice(ctx, &nkept)?, DeviceBuffer::from_slice(ctx, &[pos0])?);
        let mut work = DeviceBuffer::<f32>::zeroed(ctx, sparse_workspace(nt, heads, sparse_max_splits(k)))?;
        let (mut o16, mut o8) = (DeviceBuffer::<f32>::zeroed(ctx, qlen)?, DeviceBuffer::<f32>::zeroed(ctx, qlen)?);
        q4.attn_sparse(&stream, &dq, &dk, &dv, &mut work, &mut o16, &dkept, &dn, k, &dpos, heads, kvh, c, cap, nt)?;
        q4.attn_sparse8(&stream, &dq, &dk8, &dv8, &dks, &dvs, &mut work, &mut o8, &dkept, &dn, k, &dpos, heads, kvh, c, cap, nt)?;
        stream.synchronize()?;
        let (a, b) = (o16.to_vec()?, o8.to_vec()?);
        let same = a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits());
        let nz = b.iter().filter(|v| **v != 0.0).count();
        let case = format!("pos {pos0}.. x {nt}, K {k} (one query keeps 20): equals astral_q4_attn_sparse with power-of-two scales");
        out.push(exact("astral_q4_attn_sparse8", case, same && nz > b.len() / 2, Some(format!("{nz} of {} outputs nonzero", b.len()))));
    }
    {
        let (cap, nt, pos0, rot) = (64u32, 3u32, 5i32, 64u32);
        let width = (2 * heads + 2 * kvh) as usize * hd;
        let stride = width + 320;
        let mut x = rng.vec_f32(nt as usize * stride, 1.0);
        let vofs = (2 * heads + kvh) as usize * hd;
        x[stride + vofs..stride + vofs + hd].fill(0.0);
        for v in &mut x[2 * stride + vofs + hd..2 * stride + vofs + 2 * hd] {
            *v *= 1000.0;
        }
        let qn: Vec<f32> = rng.vec_f32(hd, 0.1).iter().map(|v| 1.0 + v).collect();
        let kn: Vec<f32> = rng.vec_f32(hd, 0.1).iter().map(|v| 1.0 + v).collect();
        let (dx, dqn, dkn) = (DeviceBuffer::from_slice(ctx, &x)?, DeviceBuffer::from_slice(ctx, &qn)?, DeviceBuffer::from_slice(ctx, &kn)?);
        let dpos = DeviceBuffer::from_slice(ctx, &[pos0])?;
        let qlen = (nt * heads) as usize * hd;
        let z = || DeviceBuffer::<f32>::zeroed(ctx, qlen);
        let (mut q1, mut g1, mut q2, mut g2) = (z()?, z()?, z()?, z()?);
        let n = (cap * kvh) as usize * hd;
        let (mut kc, mut vc) = (DeviceBuffer::<u16>::zeroed(ctx, n)?, DeviceBuffer::<u16>::zeroed(ctx, n)?);
        let (mut kc8, mut vc8) = (DeviceBuffer::<u8>::zeroed(ctx, n)?, DeviceBuffer::<u8>::zeroed(ctx, n)?);
        let (mut ks, mut vs) = (DeviceBuffer::<f32>::zeroed(ctx, (cap * kvh) as usize)?, DeviceBuffer::<f32>::zeroed(ctx, (cap * kvh) as usize)?);
        qw.attn_prep(&stream, &dx, stride, &dqn, &dkn, &mut q1, &mut g1, &mut kc, &mut vc, &dpos, heads, kvh, rot, 1e7, 1e-6, cap, nt)?;
        q4.attn_prep8(&stream, &dx, stride, &dqn, &dkn, &mut q2, &mut g2, &mut kc8, &mut vc8, &mut ks, &mut vs, &dpos, heads, kvh, rot, 1e7, 1e-6, cap, nt)?;
        stream.synchronize()?;
        let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let qg = bits(&q1.to_vec()?, &q2.to_vec()?) && bits(&g1.to_vec()?, &g2.to_vec()?);
        out.push(exact("astral_q4_attn_prep8", "q and gate equal astral_qw_attn_prep's".into(), qg, None));
        let (kh, vh, k8, v8, ksv, vsv) = (kc.to_vec()?, vc.to_vec()?, kc8.to_vec()?, vc8.to_vec()?, ks.to_vec()?, vs.to_vec()?);
        let (mut worst, mut ok, mut zeros, mut big) = (0f64, true, 0usize, 0f32);
        for (h16, b8, s) in [(&kh, &k8, &ksv), (&vh, &v8, &vsv)] {
            for t in 0..nt as usize {
                for h in 0..kvh as usize {
                    let row = (pos0 as usize + t) * kvh as usize + h;
                    let a: Vec<f32> = h16[row * hd..(row + 1) * hd].iter().map(|&u| astral_quant::f16_to_f32(u)).collect();
                    let bytes = &b8[row * hd..(row + 1) * hd];
                    let amax = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let sc = s[row];
                    if amax == 0.0 {
                        zeros += 1;
                        ok &= sc == 0.0 && bytes.iter().all(|&b| b == 0);
                        continue;
                    }
                    big = big.max(amax);
                    ok &= (f64::from(sc) * 448.0 - f64::from(amax)).abs() <= f64::from(amax) * 1e-3;
                    for (&av, &bv) in a.iter().zip(bytes) {
                        let d = f64::from(e4m3(bv) * sc);
                        let tol = f64::from(av.abs()) * (1.0 / 16.0 + 1.0 / 1024.0) + f64::from(sc) / 1024.0;
                        worst = worst.max((d - f64::from(av)).abs() / tol);
                    }
                }
            }
        }
        let pass = ok && zeros == 1 && big > 448.0 && worst <= 1.0;
        let case = "K / V rows within e4m3 rounding of the f16 rows, scale amax / 448, a zero row, a row above 448".to_string();
        out.push(exact("astral_q4_attn_prep8", case, pass, Some(format!("worst error / tolerance {worst:.3}; zero rows {zeros}; largest amax {big:.1}"))));
    }
    Ok(())
}

/// L1 (v3.0.421) ASTRAL_Q4_HC_MIX_MT: `astral_q4_hc_mix_s4r256_mt` (up to 8 tokens a block) against the per-token
/// `astral_q4_hc_mix_s4r256` at 2, 3, 5, 7 and 8 tokens (more take the tiled kernel) on Qwen4's shape (4 streams of 2048, rank 256, dz rows 260): the
/// sub-layer inputs and the inject scales bit for bit.
fn q4_hc_mix_mt_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = Qwen4Ops::new(&reg)?;
    q4.set_fast_small(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A21);
    let (s, h, r, ds) = (4usize, 2048usize, 256usize, 260usize);
    let up: Vec<u16> = rng.vec_f32(s * h * r, 0.25).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let du = DeviceBuffer::from_slice(ctx, &up)?;
    for t in [2usize, 3, 5, 7, 8] {
        let n = DeviceBuffer::from_slice(ctx, &rng.vec_f32(t * s * h, 1.0))?;
        let dz = DeviceBuffer::from_slice(ctx, &rng.vec_f32(t * ds, 2.0))?;
        let mut res = Vec::new();
        for mt in [false, true] {
            q4.set_hc_mix_mt(mt);
            let (mut inp, mut inj) = (DeviceBuffer::<f32>::zeroed(ctx, t * h)?, DeviceBuffer::<f32>::zeroed(ctx, t * s)?);
            q4.hc_mix(&stream, &n, &dz, ds, &du, r as u32, &mut inp, Some(&mut inj), s as u32, h as u32, t as u32)?;
            stream.synchronize()?;
            res.push((inp.to_vec()?, inj.to_vec()?));
        }
        q4.set_hc_mix_mt(false);
        let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let nz = res[1].0.iter().filter(|v| **v != 0.0).count() > res[1].0.len() / 2;
        let same = nz && bits(&res[0].0, &res[1].0) && bits(&res[0].1, &res[1].1);
        out.push(exact("astral_q4_hc_mix_s4r256_mt", format!("{t} tokens: inputs and inject scales bit for bit s4r256"), same, None));
    }
    Ok(())
}

/// L4 (v3.0.444, B class) ASTRAL_Q4_HC_MIX_TC: `astral_q4_hc_mix_s4r256_tc` against the per-token `astral_q4_hc_mix_s4r256` at
/// 1, 2, 3, 5, 7 and 8 tokens (prefixes of the same 8) on Qwen4's shape: the inject scales bit for bit, the sub-layer inputs within
/// a relative rms error of 3e-3 (f16 SiLU table), and each token's inputs the same bits at every width.
fn q4_hc_mix_tc_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// L1 (v3.0.422): `astral_q4d_attn_part` + `_merge` against `astral_q4d_attn` bit for bit: the draft's shape (block 8,
/// 16 heads over 2 KV heads, window 2048, a ring of 4096 rows) at the first position, inside the first window, at its end,
/// where the window wraps the ring, and one row; 8 heads over 2 KV heads with a small window and ring. Then
/// `astral_q4d_remap` against the host map (ids outside the map unchanged).
fn q4_draft_attn2_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let q4 = Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1422);
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let cases: [(u32, u32, u32, u32, u32, i32); 7] = [
        (8, 16, 2, 2048, 4096, 0),
        (8, 16, 2, 2048, 4096, 100),
        (8, 16, 2, 2048, 4096, 2040),
        (8, 16, 2, 2048, 4096, 7001),
        (8, 16, 2, 2048, 4096, 204_800),
        (1, 16, 2, 2048, 4096, 5000),
        (8, 8, 2, 64, 80, 300),
    ];
    for (nb, heads, kvh, win, rows, pos) in cases {
        let qs = (heads + 2 * kvh) * 128;
        let q = DeviceBuffer::from_slice(ctx, &rng.vec_f32((nb * qs) as usize, 1.0))?;
        let kc = DeviceBuffer::from_slice(ctx, &rng.vec_f32((rows * kvh * 128) as usize, 1.0))?;
        let vc = DeviceBuffer::from_slice(ctx, &rng.vec_f32((rows * kvh * 128) as usize, 1.0))?;
        let p = DeviceBuffer::from_slice(ctx, &[pos])?;
        let (mut o1, mut o2) = (DeviceBuffer::<f32>::zeroed(ctx, (nb * heads * 128) as usize)?, DeviceBuffer::<f32>::zeroed(ctx, (nb * heads * 128) as usize)?);
        let mut part = DeviceBuffer::<f32>::zeroed(ctx, Qwen4Ops::draft_attn_part_len(nb, heads))?;
        q4.draft_attn(&stream, &q, qs, &kc, &vc, &mut o1, &p, nb, heads, kvh, win, rows)?;
        q4.draft_attn_split(&stream, &q, qs, &kc, &vc, &mut part, &mut o2, &p, nb, heads, kvh, win, rows)?;
        stream.synchronize()?;
        let (a, b) = (o1.to_vec()?, o2.to_vec()?);
        let nz = b.iter().filter(|v| **v != 0.0).count() > b.len() / 2;
        out.push(exact("astral_q4d_attn_part", format!("{nb} rows, {heads} / {kvh} heads, window {win}, ring {rows}, position {pos}: bit for bit astral_q4d_attn"), nz && bits(&a, &b), None));
    }
    let map: Vec<i32> = (0..1000).map(|i| i * 7 + 3).collect();
    let ids: Vec<i32> = (0..112)
        .map(|i| {
            if i == 5 {
                -1
            } else if i == 9 {
                1000
            } else {
                (i * 37) % 1000
            }
        })
        .collect();
    let want: Vec<i32> = ids.iter().map(|&v| if (0..1000).contains(&v) { map[v as usize] } else { v }).collect();
    let (dm, mut di) = (DeviceBuffer::from_slice(ctx, &map)?, DeviceBuffer::from_slice(ctx, &ids)?);
    q4.draft_remap(&stream, &mut di, &dm, ids.len() as u32)?;
    stream.synchronize()?;
    out.push(exact("astral_q4d_remap", "112 ids over a map of 1000, two outside it".into(), di.to_vec()? == want, None));
    Ok(())
}

/// Q4-14e: `astral_q4_hc_mix_tiled` against `astral_q4_hc_mix` bit for bit (the sub-layer input and the inject scales):
/// Qwen4's shape (4 streams, hidden 2048, lowrank 256) at launches of one partial tile, one full tile, a full and a
/// partial one, and several, without the inject scales (the final mixer), a lowrank that is not a multiple of 32 with
/// padded dz rows, a small shape, and 8 and 1 tokens (verify and decode: both settings take astral_q4_hc_mix).
fn q4_hc_tile_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// Q4-21: `astral_q4_idx_topk2` and `astral_q4_idx_topk3` against `astral_q4_idx_topk` through `Qwen4Ops::idx_select`, equal
/// kept blocks and counts: random keys (few ties), block keys drawn from 3 rows (heavy ties: the equal-key ranks decide; at
/// 51,200 blocks more keys of the selected top byte than topk3 holds in shared memory), queries under K, a long context
/// (51,200 blocks, K 512), several score groups (t0 > 0) and rows that are not 16-byte aligned (nbmax 517).
fn q4_topk2_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = astral_kernels::qwen4::Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x42B2);
    // (K, nbmax, tokens, position, score rows, distinct block keys (0: all))
    let cases: [(u32, u32, u32, i32, u32, usize); 12] = [
        (64, 517, 200, 1500, 200, 0),
        (512, 51712, 8, 206000, 8, 0),
        (512, 51712, 1, 206000, 1, 3),
        (64, 20003, 5, 80000, 5, 0),
        (64, 20003, 5, 80000, 5, 2),
        (512, 51200, 4, 1000, 4, 0),
        (64, 517, 200, 1500, 64, 3),
        (512, 6000, 40, 23000, 40, 0),
        (512, 6000, 40, 23000, 40, 3),
        (512, 51200, 6, 204000, 3, 0),
        (512, 51200, 6, 204000, 3, 3),
        (16, 300, 37, 40, 37, 0),
    ];
    let (ih, d, c) = (4u32, 128u32, 4u32);
    for (k, nbmax, t, pos, srows, distinct) in cases {
        let (tu, nu, du) = (t as usize, nbmax as usize, d as usize);
        let qi = DeviceBuffer::from_slice(ctx, &rng.vec_f32(tu * ih as usize * du, 1.0))?;
        let keys = if distinct == 0 {
            rng.vec_f32(nu * du, 1.0)
        } else {
            let rows = rng.vec_f32(distinct * du, 1.0);
            (0..nu).flat_map(|b| rows[(b * 7 % distinct) * du..][..du].to_vec()).collect()
        };
        let bk = DeviceBuffer::from_slice(ctx, &keys)?;
        let posb = DeviceBuffer::from_slice(ctx, &[pos])?;
        let mut run = |v: u8| -> Result<(Vec<i32>, Vec<i32>)> {
            q4.set_topk2(v == 2);
            q4.set_topk3(v >= 3);
            q4.set_topk_seg(v == 4);
            q4.set_topk4(v == 5);
            q4.set_topk5(v == 6);
            let mut sc = DeviceBuffer::<f32>::zeroed(ctx, srows as usize * nu)?;
            // v 4 (TOPK_SEG): rows past the tokens hold the segments' kept indexes, as the session's kept buffer of tmax rows.
            let rows = if v == 4 { tu + 512 } else { tu };
            let mut kept = DeviceBuffer::from_slice(ctx, &vec![-1i32; rows * k as usize])?;
            let mut nk = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu])?;
            q4.idx_select(&stream, &qi, &bk, &mut sc, &mut kept, &mut nk, &posb, ih, d, c, k, nbmax, t)?;
            stream.synchronize()?;
            Ok((kept.to_vec_range(0, tu * k as usize)?, nk.to_vec()?))
        };
        let a = run(0)?;
        for (v, name) in [(2u8, "astral_q4_idx_topk2"), (3, "astral_q4_idx_topk3"), (4, "astral_q4_idx_topk_seg"), (5, "astral_q4_idx_topk4"), (6, "astral_q4_idx_topk5")] {
            let b = run(v)?;
            let full = b.1.iter().filter(|n| **n == k as i32).count();
            let case = format!("K {k} nbmax {nbmax} tokens {t} at {pos}, score rows {srows}, {distinct} distinct keys: vs astral_q4_idx_topk, equal");
            out.push(exact(name, case, a == b && b.1.iter().all(|n| *n > 0), Some(format!("{full} of {t} queries kept K"))));
        }
    }
    q4.set_topk2(false);
    q4.set_topk3(false);
    q4.set_topk_seg(false);
    q4.set_topk4(false);
    q4.set_topk5(false);
    // L4: topk4 against topk3 on the deployed tensor-core scores of 128 queries (one IDX_G group) late in a 204,800 context, and
    // the time of idx_select with each (the scores are the same work).
    q4.set_idx_mma(true);
    q4.set_idx_g(true);
    q4.set_topk3(true);
    let (k, nbmax, t, ih, d, c) = (512u32, 51712u32, 128u32, 4u32, 128u32, 4u32);
    for pos in [60000i32, 150000, 206000] {
        let (tu, nu, du) = (t as usize, nbmax as usize, d as usize);
        let qi = DeviceBuffer::from_slice(ctx, &rng.vec_f32(tu * ih as usize * du, 1.0))?;
        let bk = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nu * du, 1.0))?;
        let posb = DeviceBuffer::from_slice(ctx, &[pos])?;
        let mut sc = DeviceBuffer::<f32>::zeroed(ctx, tu * nu)?;
        let mut kept = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu * k as usize])?;
        let mut nk = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu])?;
        let mut res = Vec::new();
        for (on, m3, t5) in [(false, false, false), (true, false, false), (true, true, false), (false, false, true)] {
            q4.set_topk4(on);
            q4.set_idx_mma3(m3);
            q4.set_topk5(t5);
            q4.idx_select(&stream, &qi, &bk, &mut sc, &mut kept, &mut nk, &posb, ih, d, c, k, nbmax, t)?;
            let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
            e0.record(&stream)?;
            for _ in 0..20 {
                q4.idx_select(&stream, &qi, &bk, &mut sc, &mut kept, &mut nk, &posb, ih, d, c, k, nbmax, t)?;
            }
            e1.record(&stream)?;
            stream.synchronize()?;
            res.push((kept.to_vec()?, nk.to_vec()?, f64::from(e0.elapsed_ms(&e1)?) * 50.0));
        }
        let same = res[0].0 == res[1].0 && res[0].1 == res[1].1 && res[1].1.iter().all(|n| *n == k as i32);
        let case = format!("K {k} nbmax {nbmax}, {t} queries at {pos} (tensor-core scores): vs astral_q4_idx_topk3, equal");
        out.push(exact("astral_q4_idx_topk4", case, same, Some(format!("idx_select {:.1} us vs {:.1} us (topk3)", res[1].2, res[0].2))));
        let same3 = res[2].0 == res[1].0 && res[2].1 == res[1].1;
        let case = format!("K {k} nbmax {nbmax}, {t} queries at {pos}, with topk4: kept blocks vs astral_q4_idx_score_mma, equal");
        out.push(exact("astral_q4_idx_score_mma3", case, same3, Some(format!("idx_select {:.1} us vs {:.1} us (score_mma)", res[2].2, res[1].2))));
        let same5 = res[3].0 == res[0].0 && res[3].1 == res[0].1;
        let case = format!("K {k} nbmax {nbmax}, {t} queries at {pos} (tensor-core scores): vs astral_q4_idx_topk3, equal");
        out.push(exact("astral_q4_idx_topk5", case, same5, Some(format!("idx_select {:.1} us vs {:.1} us (topk4)", res[3].2, res[1].2))));
    }
    q4.set_idx_mma3(false);
    q4.set_topk4(false);
    q4.set_topk5(false);
    q4.set_topk3(false);
    q4.set_idx_g(false);
    q4.set_idx_mma(false);
    Ok(())
}

/// Runs `f` once, then 200 times on the clock: microseconds a time.
fn us_each(stream: &Stream, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    f()?;
    stream.synchronize()?;
    let t = Instant::now();
    for _ in 0..200 {
        f()?;
    }
    stream.synchronize()?;
    Ok(t.elapsed().as_secs_f64() * 1e6 / 200.0)
}

/// `ASTRAL_Q4_IDX_FUSE`: [`Qwen4Rows::idx_select`] in two launches against three, bit for bit (the score buffer, sentinel-filled, every row's
/// kept blocks and count), at the deployed shape: rows under K blocks, of one segment, at its bounds, of all segments; one conversation and
/// several; scores with few distinct values (ties across segments).
fn q4_rows_idx_fuse_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4_rows::{rows_table, IdxShape, Qwen4Rows, Seg, StateOff, IDX_SOLO, ROWS_MAX};
    let reg = KernelRegistry::load(ctx)?;
    let mut ops = Qwen4Rows::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1DF);
    let x = IdxShape { heads: 4, dim: 128, compress: 4, rotary: 64, theta: 1e4, eps: 1e-6, capacity: 206_848 };
    let (k, nb) = (512u32, (x.capacity / x.compress) as usize);
    let keys = |rng: &mut Rng, few: bool| {
        let mut v = rng.vec_f32(nb * 128, 1.0);
        if few {
            for b in 300..nb {
                v.copy_within((b % 300) * 128..(b % 300 + 1) * 128, b * 128);
            }
        }
        DeviceBuffer::from_slice(ctx, &v)
    };
    let banks = [keys(&mut rng, false)?, keys(&mut rng, true)?, keys(&mut rng, false)?];
    let qi = DeviceBuffer::from_slice(ctx, &rng.vec_f32(ROWS_MAX * 512, 1.0))?;
    // (bank, position, rows) of each conversation
    let cases: [&[(usize, u32, u32)]; 16] = [
        &[(0, 90, 1)],
        &[(0, 2040, 8)],
        &[(0, 3000, 5)],
        &[(0, 8000, 4)],
        &[(0, 8000, 8)],
        &[(1, 12000, 5)],
        &[(0, 16380, 8)],
        &[(1, 32764, 8)],
        &[(0, 40000, 4)],
        &[(1, 40000, 8)],
        &[(0, 65530, 8)],
        &[(0, 130000, 5)],
        &[(1, 206_840, 8)],
        &[(0, 700, 2), (1, 50000, 3), (2, 9000, 3)],
        &[(2, 200_000, 4), (1, 1, 1), (0, 32767, 2)],
        &[(0, 5000, 0), (1, 34000, 2)],
    ];
    for c in cases {
        let segs: Vec<Seg> = c.iter().map(|&(b, pos, n)| Seg { base: banks[b].device_ptr(), pos, n, k0: 0, k: 0 }).collect();
        let rows: u32 = c.iter().map(|s| s.2).sum();
        let tab = DeviceBuffer::from_slice(ctx, &rows_table(&segs)?)?;
        let off = StateOff::of(&banks[0], banks[0].device_ptr())?;
        let mut res = Vec::new();
        for fuse in [false, true] {
            ops.set_idx_fuse(if fuse { Some((DeviceBuffer::zeroed(ctx, ROWS_MAX)?, IDX_SOLO)) } else { None })?;
            let mut sc = DeviceBuffer::from_slice(ctx, &vec![-7.0f32; rows as usize * nb])?;
            let mut kept = DeviceBuffer::from_slice(ctx, &vec![-1i32; Qwen4Rows::kept_rows(x, k, rows) * k as usize])?;
            let mut nk = DeviceBuffer::from_slice(ctx, &[-1i32; ROWS_MAX])?;
            let us = us_each(&stream, || ops.idx_select(&stream, &qi, off, &mut sc, &mut kept, &mut nk, &tab, x, k, rows, segs.len() as u32))?;
            let mut kv = kept.to_vec()?;
            kv.truncate((rows * k) as usize);
            res.push((sc.to_vec()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), kv, nk.to_vec()?, us));
        }
        let (a, b) = (&res[0], &res[1]);
        let same = a.0 == b.0 && a.1 == b.1 && a.2 == b.2 && a.2[..rows as usize].iter().all(|n| *n >= 0);
        out.push(exact("astral_q4_idx_topk_fused_l", format!("conversations (keys, position, rows) {c:?}: vs three launches, equal"), same, Some(format!("{:.2} us vs {:.2} us", b.3, a.3))));
    }
    Ok(())
}

/// `ASTRAL_Q4_ATTN_FUSE`: the sparse attention, its merge and its gate in one launch against three, bit for bit: K 512, rows of a few
/// positions (every block kept, a tail alone), of a full selection with and without a tail, one row and eight.
fn q4_rows_attn_fuse_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::{sparse_max_splits, sparse_workspace, Qwen4Ops, Q4_HD};
    use astral_kernels::qwen4_rows::{rows_table, AttnShape, Kv8, Qwen4Rows, Seg, StateOff, ROWS_MAX};
    let reg = KernelRegistry::load(ctx)?;
    let (ops, q4) = (Qwen4Rows::new(&reg)?, Qwen4Ops::new(&reg)?);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0xA77);
    let a = AttnShape { heads: 16, kv_heads: 2, rotary: 64, theta: 1e4, eps: 1e-6, capacity: 4096 };
    let (k, c, hd) = (512u32, 4u32, Q4_HD as usize);
    let n = (a.capacity * a.kv_heads) as usize;
    let mut bytes = || -> Result<DeviceBuffer<u8>> {
        let v: Vec<u8> = (0..n * hd).map(|_| rng.next_u64() as u8).map(|x| if matches!(x & 0x7f, 0 | 0x7f) { x ^ 1 } else { x }).collect();
        DeviceBuffer::from_slice(ctx, &v)
    };
    let (kc, vc) = (bytes()?, bytes()?);
    let (ks, vs) = (DeviceBuffer::from_slice(ctx, &rng.vec_f32(n, 0.02))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(n, 0.02))?);
    let kv = Kv8 { kc: StateOff::of(&kc, 0)?, vc: StateOff::of(&vc, 0)?, ks: StateOff::of(&ks, 0)?, vs: StateOff::of(&vs, 0)? };
    let len = ROWS_MAX * 16 * hd;
    let (q, gate) = (DeviceBuffer::from_slice(ctx, &rng.vec_f32(len, 1.0))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(len, 2.0))?);
    let cnt = DeviceBuffer::<u32>::zeroed(ctx, ROWS_MAX * 16)?;
    for (pos, rows) in [(0u32, 3u32), (90, 8), (2046, 8), (3500, 1), (4000, 4), (4080, 8)] {
        let tab = DeviceBuffer::from_slice(ctx, &rows_table(&[Seg { base: 0, pos, n: rows, k0: 0, k: 0 }])?)?;
        let (mut kept, mut nk) = (vec![0i32; ROWS_MAX * k as usize], vec![0i32; ROWS_MAX]);
        for r in 0..rows as usize {
            let nb = (pos as usize + r + 1) / c as usize;
            let mut b: Vec<i32> = (0..nb as i32).collect();
            while b.len() > k as usize {
                b.remove((rng.next_u64() % b.len() as u64) as usize);
            }
            nk[r] = b.len() as i32;
            kept[r * k as usize..][..b.len()].copy_from_slice(&b);
        }
        let (kept, nk) = (DeviceBuffer::from_slice(ctx, &kept)?, DeviceBuffer::from_slice(ctx, &nk)?);
        let mut res = Vec::new();
        for fuse in [None, Some((&gate, &cnt))] {
            let mut work = DeviceBuffer::<f32>::zeroed(ctx, sparse_workspace(rows, 16, sparse_max_splits(k)))?;
            let mut o = DeviceBuffer::<f32>::zeroed(ctx, len)?;
            let us = us_each(&stream, || {
                ops.attn_sparse8(&stream, &q, kv, &mut work, &mut o, &kept, &nk, k, &tab, a, c, rows, fuse)?;
                if fuse.is_none() {
                    q4.mul_sigmoid(&stream, &mut o, &gate, rows as usize * 16 * hd)?;
                }
                Ok(())
            })?;
            res.push((o.to_vec()?, us));
        }
        let same = res[0].0.iter().zip(&res[1].0).all(|(x, y)| x.to_bits() == y.to_bits()) && res[0].0.iter().filter(|v| **v != 0.0 && v.is_finite()).count() == rows as usize * 16 * hd;
        out.push(exact("astral_q4_attn_sparse8_fused_l", format!("{rows} rows at {pos}, K {k}: vs three launches, equal"), same, Some(format!("{:.2} us vs {:.2} us", res[1].1, res[0].1))));
    }
    Ok(())
}

/// `ASTRAL_Q4_DRAFT_ATTN_TC=1`: the draft's attention on tensor cores against the f32 one: the same values but for the f16 rounding, at the
/// first position, inside the first window, over the ring's end, and for rows of two conversations.
fn q4_rows_draft_tc_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4_rows::{draft_table, DraftRow, DraftRows, DraftShape, StateOff};
    let reg = KernelRegistry::load(ctx)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0xD64);
    let a = DraftShape { heads: 16, kv_heads: 2, window: 2048, ring: 4096 };
    let n = (a.ring * a.kv_heads * 128) as usize;
    let qs = (a.heads + 2 * a.kv_heads) * 128;
    let q = DeviceBuffer::from_slice(ctx, &rng.vec_f32(8 * qs as usize, 1.0))?;
    let st = (0..2).map(|_| DeviceBuffer::from_slice(ctx, &rng.vec_f32(2 * n, 1.0))).collect::<Result<Vec<_>>>()?;
    let base = st[0].device_ptr();
    let (kc, vc) = (StateOff::of(&st[0].view(0, n)?, base)?, StateOff::of(&st[0].view(n, n)?, base)?);
    for (case, pos) in
        [("first position", [(0usize, 0u32), (0, 0)]), ("inside the first window", [(0, 100), (0, 100)]), ("over the ring's end", [(0, 4093), (0, 4093)]), ("two conversations", [(0, 9000), (1, 700)])]
    {
        let rows: Vec<DraftRow> = (0..8u32)
            .map(|r| {
                let (c, first) = if case == "two conversations" && r >= 5 { (1, 5) } else { (0, 0) };
                DraftRow { base: st[pos[c].0].device_ptr(), pos: pos[c].1 + r - first, first }
            })
            .collect();
        let tab = DeviceBuffer::from_slice(ctx, &draft_table(&rows, &[], &[])?)?;
        let mut res = Vec::new();
        for tc in [false, true] {
            let mut ops = DraftRows::new(&reg)?;
            ops.set_tc(tc);
            let mut part = DeviceBuffer::<f32>::zeroed(ctx, ops.part_len(8, a))?;
            let mut o = DeviceBuffer::<f32>::zeroed(ctx, 8 * (a.heads * 128) as usize)?;
            let us = us_each(&stream, || ops.attn(&stream, &q, qs, kc, vc, &mut part, &mut o, &tab, 8, a))?;
            res.push((o.to_vec()?, us));
        }
        let worst = res[0].0.iter().zip(&res[1].0).map(|(x, y)| (x - y).abs()).fold(0f32, |m, v| if v.is_nan() { f32::INFINITY } else { m.max(v) });
        let some = res[1].0.iter().filter(|v| **v != 0.0).count() > res[1].0.len() / 2;
        out.push(exact(
            "astral_q4d_attn_tc_l",
            format!("8 rows, {case}: within 2e-3 of astral_q4d_attn_part_l"),
            worst < 2e-3 && some,
            Some(format!("worst {worst:.1e}; {:.2} us vs {:.2} us", res[1].1, res[0].1)),
        ));
    }
    Ok(())
}

/// `ASTRAL_Q4_DRAFT_FUSE=1`: the convolution with the residual and norm after it, and a layer's head preparations, in one launch each against the
/// separate ones, bit for bit, at the deployed shape: rows of one and of two conversations, context rows with some missing.
fn q4_rows_draft_fuse_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::dspark::DsparkOps;
    use astral_kernels::qwen4_rows::{draft_table, DraftRow, DraftRows, DraftShape, PrepTo, StateOff};
    let reg = KernelRegistry::load(ctx)?;
    let (ops, dsp, stream) = (DraftRows::new(&reg)?, DsparkOps::new(&reg)?, Stream::new(ctx)?);
    let mut rng = Rng::new(0xDF5E);
    let (h, eps, theta) = (2048usize, 1e-6f32, 1e6f32);
    let a = DraftShape { heads: 16, kv_heads: 2, window: 2048, ring: 4096 };
    let mut buf = |n: usize, scale: f32| DeviceBuffer::from_slice(ctx, &rng.vec_f32(n, scale));
    let (x, dynamic, base, w) = (buf(8 * h, 1.0)?, buf(2 * h, 0.3)?, buf(4 * h, 1.0)?, buf(h, 1.0)?);
    let (qn, kn) = (buf(128, 1.0)?, buf(128, 1.0)?);
    let (qkvw, kvw) = (20 * 128usize, 2 * 128usize);
    let n = a.ring as usize * kvw;
    let bits = |b: &DeviceBuffer<f32>| -> Result<Vec<u32>> { Ok(b.to_vec()?.iter().map(|v| v.to_bits()).collect()) };
    let (res0, src) = (rng.vec_f32(8 * h, 1.0), rng.vec_f32(8 * qkvw, 1.0));
    for (case, second) in [("one conversation", 8usize), ("two conversations", 5)] {
        let mut st = (0..2).map(|_| DeviceBuffer::<f32>::zeroed(ctx, 2 * n)).collect::<Result<Vec<_>>>()?;
        let row = |r: usize, at: u32| {
            let (c, first) = if r >= second { (1, second) } else { (0, 0) };
            DraftRow { base: st[c].device_ptr(), pos: at + (r - first) as u32 + 700 * c as u32, first: first as u32 }
        };
        let block: Vec<DraftRow> = (0..8).map(|r| row(r, 4093)).collect();
        let feed: Vec<DraftRow> = (0..8).map(|r| if r == 6 { DraftRow::default() } else { row(r, 4085) }).collect();
        let tab = DeviceBuffer::from_slice(ctx, &draft_table(&block, &feed, &[])?)?;
        let (mut res, mut y, mut us) = (Vec::new(), Vec::new(), Vec::new());
        for fuse in [false, true] {
            let (mut r, mut o, mut c) = (DeviceBuffer::from_slice(ctx, &res0)?, DeviceBuffer::<f32>::zeroed(ctx, 8 * h)?, DeviceBuffer::<f32>::zeroed(ctx, 8 * h)?);
            let mut once = |r: &mut DeviceBuffer<f32>| {
                if fuse {
                    return ops.conv_rms(&stream, &x, &dynamic, &base, r, &w, &mut o, 8, h as u32, &tab, eps);
                }
                ops.conv(&stream, &x, &dynamic, &base, 1, Some(&mut c), None, 8, h as u32, &tab)?;
                dsp.add_rms_q8(&stream, r.device_ptr(), 8 * h, Some(&c), Some(r.device_ptr()), &w, Some(&mut o), None, 8, h as u32, eps)
            };
            once(&mut r)?;
            res.push(bits(&r)?);
            us.push(us_each(&stream, || once(&mut r))?);
            // the output after the same number of steps
            y.push(bits(&o)?);
        }
        out.push(exact(
            "astral_df2_conv_rms_l",
            format!("{case}: the bits of two launches"),
            res[0] == res[1] && y[0] == y[1] && res[0].iter().any(|v| *v != 0),
            Some(format!("{:.2} us vs {:.2} us", us[1], us[0])),
        ));
        for (part, heads) in [("block", a.heads), ("context", 0)] {
            let (stride, kq) = ((heads as usize * 128 + 2 * kvw) as u32, u64::from(heads) * 512);
            let is_feed = heads == 0;
            let base = st[0].device_ptr();
            let (kc, vc) = (StateOff::of(&st[0].view(0, n)?, base)?, StateOff::of(&st[0].view(n, n)?, base)?);
            let (mut got, mut us) = (Vec::new(), Vec::new());
            for fuse in [false, true] {
                for s in &mut st {
                    s.zero_async(&stream)?;
                }
                let s = DeviceBuffer::from_slice(ctx, &src)?;
                let once = || {
                    if fuse {
                        return ops.head_prep3(&stream, s.device_ptr(), stride, (kc, vc), (&qn, &kn), &tab, is_feed, 8, a, theta, eps);
                    }
                    if heads > 0 {
                        ops.head_prep(&stream, s.device_ptr(), stride, PrepTo::Rows(s.device_ptr()), Some(&qn), true, &tab, false, 8, heads, theta, eps)?;
                    }
                    ops.head_prep(&stream, s.device_ptr() + kq, stride, PrepTo::Ring(kc, a.ring), Some(&kn), true, &tab, is_feed, 8, 2, theta, eps)?;
                    ops.head_prep(&stream, s.device_ptr() + kq + 4 * kvw as u64, stride, PrepTo::Ring(vc, a.ring), None, false, &tab, is_feed, 8, 2, theta, eps)
                };
                once()?;
                stream.synchronize()?;
                got.push((bits(&s)?, bits(&st[0])?, bits(&st[1])?));
                us.push(us_each(&stream, once)?);
            }
            let some = got[0].1.iter().filter(|v| **v != 0).count() > 1000;
            out.push(exact(
                "astral_dsp_head_prep3_l",
                format!("{case}, {part} rows: the bits of the separate launches"),
                got[0] == got[1] && some,
                Some(format!("{:.2} us vs {:.2} us", us[1], us[0])),
            ));
        }
    }
    // Few distinct values (ties go to the lower id), then rows with fewer than 16 values, then distinct ones.
    for (n, kind) in [(65536usize, "ties"), (65536, "few values"), (65536, "random"), (40000, "random")] {
        let mut v = rng.vec_f32(7 * n, 4.0);
        match kind {
            "ties" => v.iter_mut().for_each(|x| *x = (*x * 8.0).round() / 8.0),
            "few values" => v.iter_mut().enumerate().filter(|(i, _)| i % 9001 != 5).for_each(|(_, x)| *x = f32::NEG_INFINITY),
            _ => {}
        }
        let x = DeviceBuffer::from_slice(ctx, &v)?;
        let (mut pv, mut pi) = (DeviceBuffer::<f32>::zeroed(ctx, 7 * 1024)?, DeviceBuffer::<u32>::zeroed(ctx, 7 * 1024)?);
        let (mut cv, mut ci) = (DeviceBuffer::<f32>::zeroed(ctx, 7 * 16)?, DeviceBuffer::<i32>::zeroed(ctx, 7 * 16)?);
        let (mut got, mut us) = (Vec::new(), Vec::new());
        for fuse in [false, true] {
            let mut once = || match fuse {
                true => ops.topk(&stream, &x, n as u32, n as u32, 7, (&mut pv, &mut pi), (&mut cv, &mut ci)),
                false => dsp.df2_topk(&stream, &x, n as u32, n as u32, 7, &mut pv, &mut pi, &mut cv, &mut ci),
            };
            us.push(us_each(&stream, &mut once)?);
            got.push((bits(&cv)?, ci.to_vec()?));
        }
        out.push(exact(
            "astral_df2_topk_part_s / fin_s",
            format!("7 rows of {n}, {kind}: the candidates of df2_topk"),
            got[0] == got[1] && got[0].1.iter().any(|v| *v != 0),
            Some(format!("{:.2} us vs {:.2} us", us[1], us[0])),
        ));
    }
    Ok(())
}

/// `ASTRAL_Q4_GDN_FUSE`: `gdn_conv_prep` and the recurrence with the conv state against the four launches, bit for bit (the prepared rows, the
/// outputs, both states of every conversation), at the deployed shape.
fn q4_rows_gdn_fuse_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen::{GdnShape, QwenOps};
    use astral_kernels::qwen4_rows::{rows_table, GdnPrep, GdnRows, Qwen4Rows, Seg, StateOff, ROWS_MAX};
    let reg = KernelRegistry::load(ctx)?;
    let (ops, qw) = (Qwen4Rows::new(&reg)?, QwenOps::new(&reg)?);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x6D);
    let sh = GdnShape { k_heads: 16, v_heads: 32, head_dim: 128 };
    let (vh, w) = (32usize, sh.qkv_width() as usize);
    let row = w + vh * 128;
    let mut buf = |n: usize, scale: f32| DeviceBuffer::from_slice(ctx, &rng.vec_f32(n, scale));
    let (src, prev, conv, ab) = (buf(ROWS_MAX * row, 1.0)?, buf(ROWS_MAX * row, 1.0)?, buf(4 * w, 1.0)?, buf(ROWS_MAX * 2 * vh, 3.0)?);
    let (dt_bias, old_qkv, old_beta) = (buf(vh, 2.0)?, buf(ROWS_MAX * w, 0.1)?, buf(ROWS_MAX * vh, 1.0)?);
    let neg = |v: Vec<f32>| v.into_iter().map(|x| -x.abs()).collect::<Vec<_>>();
    let (neg_a, old_g) = (DeviceBuffer::from_slice(ctx, &neg(rng.vec_f32(vh, 1.0)))?, DeviceBuffer::from_slice(ctx, &neg(rng.vec_f32(ROWS_MAX * vh, 1.0)))?);
    // a conversation's state: the conv's three rows, then the recurrence
    let states: Vec<Vec<f32>> = (0..3).map(|_| rng.vec_f32(3 * w + vh * 128 * 128, 0.3)).collect();
    // (rows, first kept row, kept rows) of each conversation
    let cases: [&[(u32, u32, u32)]; 8] = [&[(1, 0, 0)], &[(1, 0, 1)], &[(4, 0, 2)], &[(5, 0, 5)], &[(8, 0, 8)], &[(8, 2, 3)], &[(3, 0, 4), (4, 5, 2), (1, 7, 1)], &[(0, 0, 3), (2, 3, 1)]];
    for c in cases {
        let rows: u32 = c.iter().map(|s| s.0).sum();
        let mut res = Vec::new();
        for fuse in [false, true] {
            let mut st = states.iter().map(|s| DeviceBuffer::from_slice(ctx, s)).collect::<Result<Vec<_>>>()?;
            let segs: Vec<Seg> = c.iter().zip(&st).map(|(&(n, k0, k), b)| Seg { base: b.device_ptr(), pos: 100, n, k0, k }).collect();
            let tab = DeviceBuffer::from_slice(ctx, &rows_table(&segs)?)?;
            let base = st[0].device_ptr();
            let (tail, ssm) = (StateOff::of(&st[0].view(0, 3 * w)?, base)?, StateOff::of(&st[0].view(3 * w, vh * 128 * 128)?, base)?);
            let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, ROWS_MAX * n);
            let (mut qkv, mut beta, mut g, mut core) = (z(w)?, z(vh)?, z(vh)?, z(vh * 128)?);
            let mut once = || -> Result<()> {
                let kept = if fuse {
                    let x = GdnPrep { conv: &conv, ab: &ab, neg_a: &neg_a, dt_bias: &dt_bias };
                    ops.gdn_conv_prep(&stream, sh, &src, &prev, row, &x, (&mut qkv, &mut beta, &mut g), &tab, tail, rows)?;
                    Some((&prev, row, tail))
                } else {
                    ops.conv_silu(&stream, &src, &prev, row, &mut qkv, &tab, tail, &conv, w as u32, rows)?;
                    ops.conv_state(&stream, &prev, row, &tab, tail, w as u32, segs.len() as u32)?;
                    let (a, b) = (ab.view(0, ab.len())?, ab.view(vh, ab.len() - vh)?);
                    qw.gdn_prep(&stream, sh, &mut qkv, &b, &a, 2 * vh, &neg_a, &dt_bias, &mut beta, &mut g, rows)?;
                    None
                };
                let old = GdnRows { qkv: &old_qkv, beta: &old_beta, g: &old_g };
                ops.gdn_recur(&stream, &GdnRows { qkv: &qkv, beta: &beta, g: &g }, &old, w, &tab, ssm, &mut core, 16, 32, rows, segs.len() as u32, kept)
            };
            once()?;
            stream.synchronize()?;
            let mut bits: Vec<Vec<u32>> = Vec::new();
            for b in [&qkv, &beta, &g, &core].into_iter().chain(&st) {
                bits.push(b.to_vec()?.iter().map(|v| v.to_bits()).collect());
            }
            let mut again = || -> Result<()> {
                let kept = if fuse {
                    let x = GdnPrep { conv: &conv, ab: &ab, neg_a: &neg_a, dt_bias: &dt_bias };
                    ops.gdn_conv_prep(&stream, sh, &src, &prev, row, &x, (&mut qkv, &mut beta, &mut g), &tab, tail, rows)?;
                    Some((&prev, row, tail))
                } else {
                    ops.conv_silu(&stream, &src, &prev, row, &mut qkv, &tab, tail, &conv, w as u32, rows)?;
                    ops.conv_state(&stream, &prev, row, &tab, tail, w as u32, segs.len() as u32)?;
                    let (a, b) = (ab.view(0, ab.len())?, ab.view(vh, ab.len() - vh)?);
                    qw.gdn_prep(&stream, sh, &mut qkv, &b, &a, 2 * vh, &neg_a, &dt_bias, &mut beta, &mut g, rows)?;
                    None
                };
                let old = GdnRows { qkv: &old_qkv, beta: &old_beta, g: &old_g };
                ops.gdn_recur(&stream, &GdnRows { qkv: &qkv, beta: &beta, g: &g }, &old, w, &tab, ssm, &mut core, 16, 32, rows, segs.len() as u32, kept)
            };
            let us = us_each(&stream, &mut again)?;
            st.clear();
            res.push((bits, us));
        }
        let finite = res[0].0.iter().flatten().all(|b| f32::from_bits(*b).is_finite());
        // values that differ in qkv, beta, g, the output and the states
        let differ: Vec<usize> = res[0].0.iter().zip(&res[1].0).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).collect();
        out.push(exact(
            "astral_q4_gdn_conv_prep_l",
            format!("conversations (rows, first kept, kept) {c:?}: vs four launches, equal"),
            differ.iter().all(|n| *n == 0) && finite,
            Some(format!("{:.2} us vs {:.2} us, differ {differ:?}, finite {finite}", res[1].1, res[0].1)),
        ));
    }
    Ok(())
}

/// Q4-21: `Qwen4Ops::idx_select` with `set_idx_g` against without, equal kept blocks and counts (the score rows rounded down to
/// a multiple of 128: 300 queries in groups of 128 instead of 200; 162 rows of 51,200 blocks as at 204,800; under 128 rows:
/// unchanged), through the tensor-core scores and topk2 as deployed.
fn q4_idx_g_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = astral_kernels::qwen4::Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x16C);
    q4.set_idx_mma(true);
    q4.set_topk2(true);
    // (K, nbmax, tokens, position, score rows)
    let cases: [(u32, u32, u32, i32, u32); 3] = [(64, 517, 300, 1500, 200), (512, 51200, 300, 200000, 162), (64, 517, 120, 1500, 100)];
    let (ih, d, c) = (4u32, 128u32, 4u32);
    for (k, nbmax, t, pos, srows) in cases {
        let (tu, nu, du) = (t as usize, nbmax as usize, d as usize);
        let qi = DeviceBuffer::from_slice(ctx, &rng.vec_f32(tu * ih as usize * du, 1.0))?;
        let bk = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nu * du, 1.0))?;
        let posb = DeviceBuffer::from_slice(ctx, &[pos])?;
        let mut run = |on: bool| -> Result<(Vec<i32>, Vec<i32>)> {
            q4.set_idx_g(on);
            let mut sc = DeviceBuffer::<f32>::zeroed(ctx, srows as usize * nu)?;
            let mut kept = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu * k as usize])?;
            let mut nk = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu])?;
            q4.idx_select(&stream, &qi, &bk, &mut sc, &mut kept, &mut nk, &posb, ih, d, c, k, nbmax, t)?;
            stream.synchronize()?;
            Ok((kept.to_vec()?, nk.to_vec()?))
        };
        let (a, b) = (run(false)?, run(true)?);
        let case = format!("K {k} nbmax {nbmax} tokens {t} at {pos}, score rows {srows}: groups of 128 vs {srows}, equal");
        out.push(exact("astral_q4_idx_select idx_g", case, a == b && b.1.iter().all(|n| *n > 0), None));
    }
    q4.set_idx_g(false);
    q4.set_topk2(false);
    q4.set_idx_mma(false);
    Ok(())
}

/// Q4-21: `Qwen4Ops::idx_select` through `astral_q4_idx_score_mma2` and `astral_q4_idx_score_mma_pf` against `astral_q4_idx_score_mma`,
/// bit for bit (the whole
/// score buffer after the last group, sentinel-filled, and the kept blocks and counts): a block-key count that is not a multiple of
/// 128 (517), partial 64-row tiles, several groups (t0 > 0), and 51,200 blocks at K 512.
fn q4_idx_mma2_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = astral_kernels::qwen4::Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1D2);
    q4.set_idx_mma(true);
    q4.set_topk2(true);
    // (K, nbmax, tokens, position, score rows)
    let cases: [(u32, u32, u32, i32, u32); 4] = [(64, 517, 200, 1500, 200), (64, 517, 200, 1500, 70), (512, 6000, 70, 23000, 70), (512, 51200, 40, 204000, 40)];
    let (ih, d, c) = (4u32, 128u32, 4u32);
    for (k, nbmax, t, pos, srows) in cases {
        let (tu, nu, du) = (t as usize, nbmax as usize, d as usize);
        let qi = DeviceBuffer::from_slice(ctx, &rng.vec_f32(tu * ih as usize * du, 1.0))?;
        let bk = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nu * du, 1.0))?;
        let posb = DeviceBuffer::from_slice(ctx, &[pos])?;
        let mut run = |v: u8| -> Result<(Vec<u32>, Vec<i32>, Vec<i32>)> {
            q4.set_idx_mma2(v == 2);
            q4.set_idx_pf(v == 3);
            q4.set_idx_mma3(v == 4);
            let mut sc = DeviceBuffer::from_slice(ctx, &vec![-7.0f32; srows as usize * nu])?;
            let mut kept = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu * k as usize])?;
            let mut nk = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu])?;
            q4.idx_select(&stream, &qi, &bk, &mut sc, &mut kept, &mut nk, &posb, ih, d, c, k, nbmax, t)?;
            stream.synchronize()?;
            Ok((sc.to_vec()?.iter().map(|x| x.to_bits()).collect(), kept.to_vec()?, nk.to_vec()?))
        };
        let a = run(0)?;
        for (v, name) in [(2u8, "astral_q4_idx_score_mma2"), (3, "astral_q4_idx_score_mma_pf"), (4, "astral_q4_idx_score_mma3")] {
            let b = run(v)?;
            let same = a.0.iter().zip(&b.0).filter(|(x, y)| x == y).count();
            let case = format!("K {k} nbmax {nbmax} tokens {t} at {pos}, score rows {srows}: scores, kept blocks and counts vs astral_q4_idx_score_mma");
            out.push(exact(name, case, a == b && b.2.iter().all(|n| *n > 0), Some(format!("{same} of {} scores equal", a.0.len()))));
        }
    }
    q4.set_idx_mma2(false);
    q4.set_idx_pf(false);
    q4.set_idx_mma3(false);
    q4.set_topk2(false);
    q4.set_idx_mma(false);
    Ok(())
}

/// M4-B: `Qwen4Ops::idx_select` through `astral_q4_idx_score_rt` against `astral_q4_idx_score`, bit for bit (the score
/// buffer after the last group, every query's kept blocks and count): Qwen4's indexer shape (4 heads of 128, c 4) at a
/// launch of one partial row tile, several tiles with a partial one, a score buffer of fewer rows than the launch
/// (several groups, t0 > 0), queries that see more blocks than K, all of them under K, more blocks than nbmax (the
/// clamp), block counts that are not multiples of 64 or 8, one query (decode), 2 and 1 index heads (2 and 4 rows per
/// pass, a partial pass), and 2 heads of 64 (not taken: both runs use astral_q4_idx_score).
fn q4_idx_rows_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = astral_kernels::qwen4::Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x4B);
    // (heads, dim, c, K, nbmax, tokens, position, score rows)
    type IdxCase = (u32, u32, u32, u32, u32, u32, i32, u32);
    let cases: [IdxCase; 10] = [
        (4, 128, 4, 16, 300, 9, 1100, 9),
        (4, 128, 4, 16, 300, 70, 1000, 70),
        (4, 128, 4, 16, 300, 70, 1000, 24),
        (4, 128, 4, 64, 517, 200, 1500, 200),
        (4, 128, 4, 512, 300, 37, 40, 37),
        (4, 128, 4, 16, 200, 40, 1000, 40),
        (4, 128, 4, 512, 600, 1, 2390, 1),
        (2, 128, 4, 8, 133, 50, 300, 17),
        (1, 128, 4, 16, 140, 50, 700, 50),
        (2, 64, 4, 8, 133, 50, 300, 17),
    ];
    for (ih, d, c, k, nbmax, t, pos, srows) in cases {
        let (tu, iu, du, nu) = (t as usize, ih as usize, d as usize, nbmax as usize);
        let qi = DeviceBuffer::from_slice(ctx, &rng.vec_f32(tu * iu * du, 1.0))?;
        let bk = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nu * du, 1.0))?;
        let posb = DeviceBuffer::from_slice(ctx, &[pos])?;
        let mut run = |rows: bool| -> Result<(Vec<f32>, Vec<i32>, Vec<i32>)> {
            q4.set_idx_rows(rows);
            let mut sc = DeviceBuffer::from_slice(ctx, &vec![-7.0f32; srows as usize * nu])?;
            let mut kept = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu * k as usize])?;
            let mut nk = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu])?;
            q4.idx_select(&stream, &qi, &bk, &mut sc, &mut kept, &mut nk, &posb, ih, d, c, k, nbmax, t)?;
            stream.synchronize()?;
            Ok((sc.to_vec()?, kept.to_vec()?, nk.to_vec()?))
        };
        let (a, b) = (run(false)?, run(true)?);
        let same = a.0.iter().zip(&b.0).all(|(x, y)| x.to_bits() == y.to_bits()) && a.1 == b.1 && a.2 == b.2;
        let scored = b.0.iter().filter(|v| **v != -7.0).count();
        let case = format!("heads {ih} dim {d} c {c} K {k} nbmax {nbmax} tokens {t} at {pos}, score rows {srows}: vs astral_q4_idx_score, bit for bit");
        out.push(exact("astral_q4_idx_score_rt", case, same && scored > 0, Some(format!("{scored} scores written"))));
    }
    q4.set_idx_rows(true);
    Ok(())
}

/// L4 (v3.0.448): `ASTRAL_Q4_IDX_K16`. (1) `Qwen4Ops::idx_prep` with f16 block keys writes `f32_to_f16` of the f32 run's keys
/// (astral_q4_idx_blocks16 against astral_q4_idx_blocks); (2) `idx_select` on f16 keys (astral_q4_idx_score_rt16, and _mma16
/// under IDX_MMA) against the f32 kernels on the same keys widened back to f32, bit for bit (scores, kept blocks, counts).
fn q4_idx_k16_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = astral_kernels::qwen4::Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x4C);
    let pack = |h: &[u16]| -> Vec<f32> { h.chunks(2).map(|p| f32::from_bits(u32::from(p[0]) | (u32::from(p[1]) << 16))).collect() };
    let unpack = |v: &[f32]| -> Vec<u16> {
        v.iter()
            .flat_map(|x| {
                let b = x.to_bits();
                [(b & 0xffff) as u16, (b >> 16) as u16]
            })
            .collect()
    };
    // (1) block keys: 4 heads of 128, c 4, rotary 64, capacity 256, 37 tokens at 10 and 5 at 47 (a block finished across launches).
    {
        let (ih, d, c, cap) = (4u32, 128u32, 4u32, 256u32);
        let w = ((ih + 1) * d) as usize;
        let qn = DeviceBuffer::from_slice(ctx, &rng.vec_f32(d as usize, 1.0))?;
        let kn = DeviceBuffer::from_slice(ctx, &rng.vec_f32(d as usize, 1.0))?;
        let launches = [(10i32, 37u32), (47, 5)];
        let qks: Vec<Vec<f32>> = launches.iter().map(|&(_, t)| rng.vec_f32(t as usize * w, 1.0)).collect();
        let mut run = |k16: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            q4.set_idx_k16(k16);
            let mut raw = DeviceBuffer::<f32>::zeroed(ctx, (cap * d) as usize)?;
            let mut bk = DeviceBuffer::<f32>::zeroed(ctx, (cap / c * d) as usize)?;
            let mut qis = Vec::new();
            for (&(pos, t), qk) in launches.iter().zip(&qks) {
                let qkb = DeviceBuffer::from_slice(ctx, qk)?;
                let posb = DeviceBuffer::from_slice(ctx, &[pos])?;
                let mut qi = DeviceBuffer::<f32>::zeroed(ctx, (t * ih * d) as usize)?;
                q4.idx_prep(&stream, &qkb, w, 0, &qn, &kn, &mut qi, &mut raw, &mut bk, &posb, ih, d, c, 64, 10000.0, 1e-6, cap, t)?;
                stream.synchronize()?;
                qis.extend(qi.to_vec()?);
            }
            Ok((qis, raw.to_vec()?, bk.to_vec()?))
        };
        let (a, b) = (run(false)?, run(true)?);
        let h = unpack(&b.2);
        let nz = a.2.iter().filter(|v| **v != 0.0).count();
        let same = a.0 == b.0 && a.1 == b.1 && a.2.iter().zip(&h).all(|(x, y)| astral_quant::f32_to_f16(*x) == *y);
        out.push(exact(
            "astral_q4_idx_blocks16",
            "4 heads of 128, c 4: 37 tokens at 10 then 5 at 47: f16 keys = f32_to_f16 of the f32 keys".to_string(),
            same && nz > 0,
            Some(format!("{nz} key values written")),
        ));
    }
    // (2) scores on f16 keys. (heads, dim, c, K, nbmax, tokens, position, score rows, IDX_MMA)
    type K16Case = (u32, u32, u32, u32, u32, u32, i32, u32, bool);
    let cases: [K16Case; 7] = [
        (4, 128, 4, 16, 300, 9, 1100, 9, true),
        (4, 128, 4, 512, 600, 1, 2390, 1, true),
        (4, 128, 4, 64, 517, 200, 1500, 200, true),
        (4, 128, 4, 64, 517, 200, 1500, 200, false),
        (4, 128, 4, 16, 300, 70, 1000, 24, true),
        (2, 128, 4, 8, 133, 50, 300, 17, false),
        (1, 128, 4, 16, 140, 50, 700, 50, true),
    ];
    for (ih, d, c, k, nbmax, t, pos, srows, mma) in cases {
        let (tu, iu, du, nu) = (t as usize, ih as usize, d as usize, nbmax as usize);
        let qi = DeviceBuffer::from_slice(ctx, &rng.vec_f32(tu * iu * du, 1.0))?;
        let h: Vec<u16> = rng.vec_f32(nu * du, 1.0).iter().map(|&x| astral_quant::f32_to_f16(x)).collect();
        let bk32 = DeviceBuffer::from_slice(ctx, &h.iter().map(|&u| astral_quant::f16_to_f32(u)).collect::<Vec<f32>>())?;
        let mut hp = h.clone();
        hp.resize(2 * nu * du, 0);
        let bk16 = DeviceBuffer::from_slice(ctx, &pack(&hp))?;
        let posb = DeviceBuffer::from_slice(ctx, &[pos])?;
        q4.set_idx_mma(mma);
        let mut run = |k16: bool| -> Result<(Vec<f32>, Vec<i32>, Vec<i32>)> {
            q4.set_idx_k16(k16);
            let mut sc = DeviceBuffer::from_slice(ctx, &vec![-7.0f32; srows as usize * nu])?;
            let mut kept = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu * k as usize])?;
            let mut nk = DeviceBuffer::from_slice(ctx, &vec![-1i32; tu])?;
            q4.idx_select(&stream, &qi, if k16 { &bk16 } else { &bk32 }, &mut sc, &mut kept, &mut nk, &posb, ih, d, c, k, nbmax, t)?;
            stream.synchronize()?;
            Ok((sc.to_vec()?, kept.to_vec()?, nk.to_vec()?))
        };
        let (a, b) = (run(false)?, run(true)?);
        let same = a.0.iter().zip(&b.0).all(|(x, y)| x.to_bits() == y.to_bits()) && a.1 == b.1 && a.2 == b.2;
        let scored = b.0.iter().filter(|v| **v != -7.0).count();
        let case = format!("heads {ih} dim {d} c {c} K {k} nbmax {nbmax} tokens {t} at {pos}, score rows {srows}, IDX_MMA {mma}: f16 keys vs the f32 kernels on them, bit for bit");
        out.push(exact("astral_q4_idx_score_rt16", case, same && scored > 0, Some(format!("{scored} scores written"))));
    }
    q4.set_idx_k16(false);
    q4.set_idx_mma(false);
    Ok(())
}

/// Q4-14: `Qwen4Ops::argmax_rows` against the host's first-largest argmax: random vocabulary-sized rows, and
/// rows (`stride` > `n`, larger padding that must be ignored) with ties, NaN, infinities, signed zeros and
/// nothing above -inf.
/// Q4-14d: the P1 prefill kernels. astral_gemm_bf16_tf32 against an f64 reference on its operands (BF16 weights,
/// TF32-rounded activations), against the GEMV (P0) within the TF32 rounding, and a row's outputs keeping their bits in
/// a shorter launch. The routed-expert path (Gemv::sort_slots, astral_moe_mma_items, Gemv::launch_mma with f16
/// activations) against an f64 reference on f16-rounded activations and the per-expert scale, ids clamped as the GEMV
/// clamps them.
fn q4_p1_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

fn q4_moe_sort_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

fn q4_moe_group_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_moe_group(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x14B);
    let mats = 16usize;
    // Verify-like routing (8 tokens x 8 of a few experts), one expert taking 20 slots (three passes), ids out of range
    // (clamped to the last expert, merging with its slots), the smallest launch, and 64 slots over all experts.
    let verify: Vec<i32> = (0..64).map(|i| ((i % 8) * 2 + (i / 8) % 3) as i32 % mats as i32).collect();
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

fn q4_argmax_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = astral_kernels::qwen4::Qwen4Ops::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let host = |l: &[f32]| l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as i32;
    let mut rng = Rng::new(0x414);
    let n = 248_320usize;
    let mut cases: Vec<(String, usize, usize, Vec<f32>)> = vec![("random 8 x 248320".into(), n, n, rng.vec_f32(8 * n, 4.0))];
    let (m, st) = (5000usize, 5003usize);
    let mut edge: Vec<Vec<f32>> = (0..7).map(|_| vec![-1.0f32; m]).collect();
    for i in [17, 900, 4001] {
        edge[0][i] = 3.0;
    }
    for (i, v) in [(0, f32::NAN), (10, f32::NAN), (50, 2.0), (60, f32::NAN), (70, 2.0)] {
        edge[1][i] = v;
    }
    edge[2].fill(f32::NEG_INFINITY);
    edge[3][4000] = f32::INFINITY;
    edge[3][4500] = f32::INFINITY;
    edge[4].fill(f32::NEG_INFINITY);
    edge[4][3] = f32::NAN;
    edge[5][m - 1] = 0.5;
    edge[6][7] = -0.0;
    edge[6][2] = 0.0;
    let mut flat = vec![9.0f32; edge.len() * st];
    for (r, v) in edge.iter().enumerate() {
        flat[r * st..r * st + m].copy_from_slice(v);
    }
    cases.push(("edges 7 x 5000 (stride 5003)".into(), m, st, flat));
    // ARGMAX_MB: rows under ARGMAX_MB_P values (empty chunks), a tie across chunk borders, the largest at the last index.
    let mut small = vec![-2.0f32; 3 * 100];
    small[5] = 1.0;
    small[100 + 99] = 1.0;
    small[200 + 40] = 7.0;
    small[200 + 41] = 7.0;
    cases.push(("short 3 x 100".into(), 100, 100, small));
    let mut tie = rng.vec_f32(2 * n, 1.0);
    for i in [n / 128 * 3 + 1, n / 128 * 3 - 1, n - 1] {
        tie[i] = 9.0;
    }
    tie[n + n - 1] = 50.0;
    cases.push(("chunk-border tie 2 x 248320".into(), n, n, tie));
    for (name, n, st, x) in cases {
        let rows = x.len() / st;
        let dx = DeviceBuffer::from_slice(ctx, &x)?;
        let want: Vec<i32> = (0..rows).map(|r| host(&x[r * st..r * st + n])).collect();
        let mut d = DeviceBuffer::<i32>::zeroed(ctx, rows)?;
        q4.argmax_rows(&stream, &dx, n as u32, st, &mut d, rows as u32)?;
        stream.synchronize()?;
        let got = d.to_vec()?;
        out.push(exact("q4_argmax_rows", name.clone(), got == want, Some(format!("got {got:?}, want {want:?}"))));
        q4.set_argmax_mb(true);
        let mut part = DeviceBuffer::<u32>::zeroed(ctx, rows * astral_kernels::qwen4::ARGMAX_MB_P as usize * 2)?;
        let mut d = DeviceBuffer::from_slice(ctx, &vec![-7i32; rows])?;
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            q4.argmax_rows_mb(&stream, &dx, n as u32, st, &mut part, &mut d, rows as u32)?;
        }
        stream.synchronize()?;
        let tm = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            q4.argmax_rows(&stream, &dx, n as u32, st, &mut d, rows as u32)?;
        }
        stream.synchronize()?;
        let t1 = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
        q4.argmax_rows_mb(&stream, &dx, n as u32, st, &mut part, &mut d, rows as u32)?;
        stream.synchronize()?;
        let got = d.to_vec()?;
        q4.set_argmax_mb(false);
        out.push(exact("astral_q4_argmax_part", name, got == want, Some(format!("got {got:?}, want {want:?}; {tm:.1} us vs {t1:.1} us"))));
    }
    // Q4-21 (ASTRAL_Q4_GPU_SAMPLE): astral_q4_sample_cand against the host's candidate set (largest finite logit, then every finite
    // logit >= max - span in f32): rows with peaks, NaN and inf, a row with nothing finite, and a flat row past the cap.
    let cap = 4096usize;
    let mut x = rng.vec_f32(4 * n, 3.0);
    x[17] = 30.0;
    x[18] = 12.5;
    x[19] = f32::NAN;
    x[20] = f32::INFINITY;
    x[n + 5] = 8.95;
    for v in &mut x[2 * n..3 * n] {
        *v = f32::NEG_INFINITY;
    }
    x[3 * n..].fill(0.5);
    let dx = DeviceBuffer::from_slice(ctx, &x)?;
    for span in [6.0f32, 20.0] {
        let mut d = DeviceBuffer::<u32>::zeroed(ctx, 2 * 4 * (1 + cap))?;
        let spans = DeviceBuffer::from_slice(ctx, &[span; 4])?;
        let t0 = std::time::Instant::now();
        q4.sample_cand(&stream, &dx, n as u32, n, &spans, cap as u32, &mut d, 4)?;
        stream.synchronize()?;
        let us = t0.elapsed().as_secs_f64() * 1e6;
        let all = d.to_vec()?;
        let mut ok = true;
        let mut info = format!("{us:.0} us;");
        for r in 0..4 {
            let row = &x[r * n..(r + 1) * n];
            let m = row.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
            let mut want: Vec<(u32, u32)> =
                if m.is_finite() { row.iter().enumerate().filter(|(_, v)| v.is_finite() && **v >= m - span).map(|(i, v)| (i as u32, v.to_bits())).collect() } else { Vec::new() };
            let (gm, cnt) = (f32::from_bits(all[2 * r]), all[2 * r + 1] as usize);
            ok &= gm.to_bits() == m.to_bits() && cnt == want.len();
            if cnt <= cap {
                let b = 2 * 4 + 2 * cap * r;
                let mut got: Vec<(u32, u32)> = all[b..b + 2 * cnt].as_chunks::<2>().0.iter().map(|p| (p[0], p[1])).collect();
                got.sort_unstable();
                want.sort_unstable();
                ok &= got == want;
            }
            info += &format!(" row {r}: max {gm} count {cnt} (want {});", want.len());
        }
        out.push(exact("astral_q4_sample_cand", format!("4 x {n}, span {span}"), ok, Some(info)));
    }
    // S4-a (ASTRAL_Q4_SAMPLE_SEL): astral_q4_sel_* against the host's sets: the span when it holds at most cap logits, else
    // with 0 < k <= cap every finite logit >= the k-th largest in the span (None when that is over cap), else None. Rows: a
    // peak, uniform (the span holds the whole row), nothing finite, flat (ties past the cap), quarter steps (ties at the k-th),
    // and NaN / inf among small values.
    let rows = 6usize;
    let mut y = rng.vec_f32(rows * n, 3.0);
    y[17] = 30.0;
    y[2 * n..3 * n].fill(f32::NEG_INFINITY);
    y[3 * n..4 * n].fill(0.5);
    for v in &mut y[4 * n..5 * n] {
        *v = (*v * 4.0).round() / 4.0;
    }
    for (j, v) in y[5 * n..].iter_mut().enumerate() {
        *v = match j % 1000 {
            7 => f32::NAN,
            8 => f32::INFINITY,
            9 => f32::NEG_INFINITY,
            _ => *v / 3.0,
        };
    }
    let dy = DeviceBuffer::from_slice(ctx, &y)?;
    let mut sel = DeviceBuffer::<u32>::zeroed(ctx, astral_kernels::qwen4::sample_sel_scratch(rows))?;
    let mut so = DeviceBuffer::<u32>::zeroed(ctx, rows * (3 + 2 * cap))?;
    for span in [6.0f32, 20.0] {
        for k in [0u32, 1, 20, 4096, 5000] {
            q4.sample_sel(&stream, &dy, n as u32, n, span, cap as u32, k, &mut sel, &mut so, rows as u32)?;
            stream.synchronize()?;
            let all = so.to_vec()?;
            let mut ok = true;
            let mut info = String::new();
            for r in 0..rows {
                let row = &y[r * n..(r + 1) * n];
                let m = row.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
                let want: Option<Vec<(u32, u32)>> = if !m.is_finite() {
                    Some(Vec::new())
                } else {
                    let lo = m - span;
                    let keep = |th: f32| -> Vec<(u32, u32)> { row.iter().enumerate().filter(|(_, v)| v.is_finite() && **v >= th).map(|(i, v)| (i as u32, v.to_bits())).collect() };
                    let inspan = keep(lo);
                    if inspan.len() <= cap {
                        Some(inspan)
                    } else if k == 0 || k as usize > cap {
                        None
                    } else {
                        let mut vals: Vec<f32> = inspan.iter().map(|p| f32::from_bits(p.1)).collect();
                        vals.sort_unstable_by(|a, b| b.total_cmp(a));
                        let set = keep(vals[k as usize - 1]);
                        if set.len() > cap {
                            None
                        } else {
                            Some(set)
                        }
                    }
                };
                let (gm, cnt, off) = (all[3 * r], all[3 * r + 1], all[3 * r + 2] as usize);
                let got: Option<Vec<(u32, u32)>> = (cnt != u32::MAX).then(|| {
                    let b = 3 * rows + 2 * off;
                    let mut g: Vec<(u32, u32)> = all[b..b + 2 * cnt as usize].as_chunks::<2>().0.iter().map(|p| (p[0], p[1])).collect();
                    g.sort_unstable();
                    g
                });
                ok &= gm == m.to_bits() && got == want;
                info += &format!(" row {r}: {}/{};", got.as_ref().map_or(-1, |g| g.len() as i64), want.as_ref().map_or(-1, |w| w.len() as i64));
            }
            if span == 20.0 && k == 20 {
                let t0 = Instant::now();
                for _ in 0..20 {
                    q4.sample_sel(&stream, &dy, n as u32, n, span, cap as u32, k, &mut sel, &mut so, rows as u32)?;
                }
                stream.synchronize()?;
                let us_sel = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
                let spans = DeviceBuffer::from_slice(ctx, &[span; 6])?;
                let mut d = DeviceBuffer::<u32>::zeroed(ctx, 2 * rows * (1 + cap))?;
                let t0 = Instant::now();
                for _ in 0..20 {
                    q4.sample_cand(&stream, &dy, n as u32, n, &spans, cap as u32, &mut d, rows as u32)?;
                }
                stream.synchronize()?;
                info += &format!(" {us_sel:.1} us per call vs sample_cand {:.1} us per launch", t0.elapsed().as_secs_f64() * 1e6 / 20.0);
            }
            out.push(exact("astral_q4_sel", format!("{rows} x {n}, span {span}, k {k}"), ok, Some(info)));
        }
    }
    Ok(())
}

/// Q4-21 ASTRAL_GDN_C8: `astral_qw_gdn_chunk8` (8-token sub-chunks) against `astral_qw_gdn_recur8` (one token at a time) on
/// Qwen4's GDN shape: outputs and the final state, from a nonzero state, with token counts that leave partial stages and sub-chunks.
fn gdn_c8_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen::{GdnShape, QwenOps};
    let reg = KernelRegistry::load(ctx)?;
    // recur8 (the reference here), chunk8, recur16, recur8v, recur8u2, recur8u4, recur8u5 (the last four bit for bit recur8)
    let mut ops = [QwenOps::new(&reg)?, QwenOps::new(&reg)?, QwenOps::new(&reg)?, QwenOps::new(&reg)?, QwenOps::new(&reg)?, QwenOps::new(&reg)?, QwenOps::new(&reg)?];
    ops[0].set_gdn_long(false, false, true)?;
    ops[1].set_gdn_long(true, false, false)?;
    ops[2].set_gdn_long(false, true, false)?;
    ops[3].set_gdn_long(false, false, true)?;
    ops[3].set_gdn_r8v(true);
    for (o, u) in ops[4..].iter_mut().zip([2u8, 4, 5]) {
        o.set_gdn_long(false, false, true)?;
        o.set_gdn_r8v(true);
        o.set_gdn_r8u(u);
    }
    let names = ["astral_qw_gdn_recur8", "astral_qw_gdn_chunk8", "astral_qw_gdn_recur16", "astral_qw_gdn_recur8v", "astral_qw_gdn_recur8u2", "astral_qw_gdn_recur8u4", "astral_qw_gdn_recur8u5"];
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
            o.gdn(&stream, sh, &mut q, &db, &da, vh, &dn, &ddt, &mut be, &mut g, &mut st, &mut y, nt as u32, None)?;
            stream.synchronize()?;
            res.push((y.to_vec()?, st.to_vec()?));
            // Timing (prep + recurrence, in place again: the values no longer matter).
            let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
            e0.record(&stream)?;
            for _ in 0..10 {
                o.gdn(&stream, sh, &mut q, &db, &da, vh, &dn, &ddt, &mut be, &mut g, &mut st, &mut y, nt as u32, None)?;
            }
            e1.record(&stream)?;
            stream.synchronize()?;
            times.push(f64::from(e0.elapsed_ms(&e1)?) * 100.0);
        }
        let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for i in 3..7 {
            out.push(exact(
                names[i],
                format!("GDN 16/32 heads, {nt} tokens: outputs and final state bit for bit astral_qw_gdn_recur8"),
                bits(&res[i].0, &res[0].0) && bits(&res[i].1, &res[0].1),
                Some(format!("prep + recurrence {:.1} us vs recur8 {:.1} us", times[i], times[0])),
            ));
        }
        for i in 1..3 {
            let (eo, es) = (compare(&res[i].0, &res[0].0), compare(&res[i].1, &res[0].1));
            let error = if eo.max_scaled >= es.max_scaled { eo } else { es };
            out.push(CaseResult {
                kernel: names[i],
                case: format!("GDN 16/32 heads, {nt} tokens: outputs and final state vs astral_qw_gdn_recur8"),
                pass: error.max_scaled <= 2e-4,
                error,
                tolerance: 2e-4,
                info: Some(format!("outputs max_abs {:.3e}, state max_abs {:.3e}; prep + recurrence {:.1} us vs recur8 {:.1} us", eo.max_abs, es.max_abs, times[i], times[0])),
            });
        }
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_HC_MIX2: `astral_q4_hc_mix_mma2` (two blocks per SM) bit for bit `astral_q4_hc_mix_mma` on Qwen4's shape
/// (H 2048, rank 256) and on partial row tiles, with timing.
fn hc_mix2_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
fn hc_lazy_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
fn preq_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// Q4-21 ASTRAL_Q4_QX_SHARE: `Gemv::launch_tf32` of a dense Q8_0 matrix (the int8 path quantises x itself) bit for bit
/// `Gemv::quantize` into activations with an f16 copy (the routed experts' `qx`) then `Gemv::launch_q8_s8_l` on them.
/// Q4-21 ASTRAL_Q4_PF_PIN: an asynchronous copy from page-locked memory leaves the same bytes as the synchronous pageable copy,
/// and only the prefix (the rest of the buffer untouched).
fn pinned_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_gpu::PinnedBuffer;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x919);
    let (cap, n) = (1usize << 22, 3_000_001usize);
    let src: Vec<u8> = rng.vec_f32(n, 1.0).iter().map(|v| v.to_bits() as u8).collect();
    let mut pin = PinnedBuffer::<u8>::zeroed(ctx, cap)?;
    pin.as_mut_slice()[..n].copy_from_slice(&src);
    let (mut a, mut b) = (DeviceBuffer::from_slice(ctx, &vec![7u8; cap])?, DeviceBuffer::from_slice(ctx, &vec![7u8; cap])?);
    a.copy_prefix_from_slice(&src)?;
    b.copy_prefix_from_pinned_async(&pin, n, &stream)?;
    stream.synchronize()?;
    let (a, b) = (a.to_vec()?, b.to_vec()?);
    let ok = a == b && b[..n] == src[..] && b[n..].iter().all(|&v| v == 7) && pin.len() == cap;
    out.push(exact("pinned_h2d_async", format!("{n} of {cap} bytes: the pinned async prefix copy equals the pageable one"), ok, None));
    Ok(())
}

/// Q4-21 ASTRAL_Q4_MIX_Q: `hc_mix_mma{,_norm}_into` bit for bit the mix then `quantize` (mix output, int8 values, scales and f16
/// copy), and the int8 GEMM on its workspace fill (`s8_fill` + `launch_s8_filled`) bit for bit `launch_tf32` on the mix output.
fn mix_q_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
    for &(nt, lazy, mix2) in &[(300usize, false, true), (4096, true, true), (37, true, false), (1000, false, false)] {
        let mut g = Gemv::new(&reg)?;
        g.set_hc_mix2(mix2);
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
        if fits {
            g.launch_tf32(&stream, &m, &ia, h as u32, &mut ya, nt as u32)?;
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
    }
    Ok(())
}

/// L4 ASTRAL_Q4_PF_BF16S: the BF16-stream kernels against their f32 forms. Readers (rms_groups_2048, ple_gate, the dz GEMM through
/// _mnb / _mwb / _mwrb, the lazy mixes _nb / _2nb / _nqb / _2nqb / _64nqb) on BF16 streams bit for bit the f32 kernels on the same
/// values widened; writers (embed_streams, add, hc_inject, hc_inject_inv_2048, moe_combine_inject_inv_2048) store the f32 kernels'
/// results rounded to nearest even, and the inject 1 / rms within 4e-6 of the f64 value over the stored streams.
fn pf_bf16s_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    pf_s16_cases(ctx, out, false)?;
    pf_s16_cases(ctx, out, true)?;
    pf_y16_cases(ctx, out)
}

/// L4 (`ASTRAL_Q4_PF_Y16`): the t128w down GEMM storing y in f16 (`astral_gemm_*_s8_t128wh`) stores the f32 kernel's values rounded
/// to nearest even (saturated), on the six IQ types at Qwen4's down shape (2048 x 512), 6,000 slots over 16 experts, with timing; and
/// the combines reading f16 y (`astral_q4_moe_combine_inject_inv_2048_hy` on f16 streams, `astral_q4_moe_combine_y16`) bit for bit
/// their f32-y forms on the widened values.
fn pf_y16_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_iq_s8(true);
    g.set_iq_t128(true);
    g.set_iq_raw(true);
    g.set_iq_w8(true);
    g.set_iq_lb(true);
    g.set_iq_t256(false);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x7916);
    let (mats, slots, n, k) = (16usize, 6000usize, 2048usize, 512usize);
    // Rounded to nearest even, saturated (clamp keeps NaN).
    let h16 = |f: f32| astral_quant::f32_to_f16(f.clamp(-65504.0, 65504.0));
    for ty in [GemvType::Iq3S, GemvType::Iq3Xxs, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq1M] {
        let ids: Vec<i32> = (0..slots).map(|_| (rng.next_u64() % mats as u64) as i32).collect();
        let raw = random_ggml(&mut rng, ty, mats, n, k);
        let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, mats as u32, &raw, &[], None)?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(slots * k, 1.0))?;
        let dids = DeviceBuffer::from_slice(ctx, &ids)?;
        let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, slots)?, DeviceBuffer::<i32>::zeroed(ctx, mats + 1)?);
        let mut qx = QAct::with_f16(ctx, k as u32, slots as u32)?;
        g.sort_slots(&stream, &dids, mats as u32, &mut order, &mut start)?;
        g.quantize(&stream, &dx, k as u32, slots as u32, &mut qx)?;
        let tok = g.iq_s8_tok(&m);
        let max_items = mats + slots.div_ceil(tok as usize);
        let (mut items, mut idx) = (DeviceBuffer::<u32>::zeroed(ctx, 3 * max_items)?, DeviceBuffer::<u32>::zeroed(ctx, slots)?);
        let ni = g.moe_mma_items_tok(&stream, &order, &start, slots as u32, mats as u32, &mut items, &mut idx, tok)?;
        let mut y = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
        let mut yh = DeviceBuffer::<u16>::zeroed(ctx, slots * n)?;
        let ev: Vec<Event> = (0..3).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
        ev[0].record(&stream)?;
        for _ in 0..10 {
            g.launch_mma(&stream, &m, &qx, slots as u32, &mut y, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
        }
        ev[1].record(&stream)?;
        let mut ran = true;
        for _ in 0..10 {
            ran &= g.launch_mma_y16(&stream, &m, &qx, slots as u32, &mut yh, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
        }
        ev[2].record(&stream)?;
        stream.synchronize()?;
        let us = |a: usize| -> Result<f64> { Ok(f64::from(ev[a].elapsed_ms(&ev[a + 1])?) * 100.0) };
        let (y, yh) = (y.to_vec()?, yh.to_vec()?);
        let nz = y.iter().filter(|v| **v != 0.0).count() > y.len() / 2;
        let bad = y.iter().zip(&yh).filter(|(a, b)| h16(**a) != **b).count();
        out.push(exact(
            "astral_gemm_iq_s8_t128wh",
            format!("{ty:?} down {n} x {k}, {slots} slots over {mats} experts: f16 y the t128w kernel's f32 values rounded to nearest even"),
            ran && nz && bad == 0,
            Some(format!("{bad} differ; {:.1} us vs {:.1} us (f32 y)", us(1)?, us(0)?)),
        ));
    }
    // The combines on f16 y.
    let mut q4 = Qwen4Ops::new(&reg)?;
    q4.set_fast_small(true);
    q4.set_stream_f16(true);
    let (s, h, kk, sgw, eps) = (4usize, 2048usize, 8usize, 3usize, 1e-6f32);
    for &nt in &[37usize, 1000] {
        let yv: Vec<u16> = rng.vec_f32(nt * kk * h, 4.0).iter().map(|v| h16(*v)).collect();
        let yw: Vec<f32> = yv.iter().map(|v| astral_quant::f16_to_f32(*v)).collect();
        let (dyh, dyw) = (DeviceBuffer::from_slice(ctx, &yv)?, DeviceBuffer::from_slice(ctx, &yw)?);
        let dw = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * kk, 0.5))?;
        let dsy = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * h, 1.0))?;
        let dsg = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * sgw, 1.0))?;
        let dinj = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * s, 0.5))?;
        let xs: Vec<u16> = rng.vec_f32(nt * s * h, 1.0).iter().map(|v| h16(*v)).collect();
        let (mut xa, mut xb) = (DeviceBuffer::from_slice(ctx, &xs)?, DeviceBuffer::from_slice(ctx, &xs)?);
        let (mut ia, mut ib) = (DeviceBuffer::<f32>::zeroed(ctx, nt * s)?, DeviceBuffer::<f32>::zeroed(ctx, nt * s)?);
        let fa = q4.moe_combine_inject_inv(&stream, &mut xa, &dyw, &dw, kk as u32, &dsy, &dsg, sgw, &dinj, &mut ia, s as u32, h as u32, eps, nt as u32)?;
        let fb = q4.moe_combine_inject_inv(&stream, &mut xb, &dyh, &dw, kk as u32, &dsy, &dsg, sgw, &dinj, &mut ib, s as u32, h as u32, eps, nt as u32)?;
        let (mut oa, mut ob) = (DeviceBuffer::<f32>::zeroed(ctx, nt * h)?, DeviceBuffer::<f32>::zeroed(ctx, nt * h)?);
        q4.moe_combine(&stream, &dyw, &dw, kk as u32, &dsy, &dsg, sgw, &mut oa, h as u32, nt as u32)?;
        q4.moe_combine(&stream, &dyh, &dw, kk as u32, &dsy, &dsg, sgw, &mut ob, h as u32, nt as u32)?;
        stream.synchronize()?;
        let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let (oa, ob) = (oa.to_vec()?, ob.to_vec()?);
        let inj = fa && fb && xa.to_vec()? == xb.to_vec()? && bits(&ia.to_vec()?, &ib.to_vec()?);
        let comb = bits(&oa, &ob) && ob.iter().filter(|v| **v != 0.0).count() > ob.len() / 2;
        out.push(exact(
            "astral_q4_moe_combine_inject_inv_2048_hy",
            format!("{nt} tokens, top-{kk} + shared, f16 streams: combine_inject_inv and moe_combine on f16 y bit for bit on the widened values"),
            inj && comb,
            Some(format!("combine_inject_inv {inj}, moe_combine {comb}")),
        ));
    }
    Ok(())
}

/// L4: the 16-bit residual-stream kernels, BF16 (`ASTRAL_Q4_PF_BF16S`) or f16 (`ASTRAL_Q4_PF_F16S`, saturated at +-65504).
fn pf_s16_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>, f16: bool) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = Qwen4Ops::new(&reg)?;
    q4.set_fast_small(true);
    q4.set_stream_f16(f16);
    let fmt = if f16 { "f16" } else { "BF16" };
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
    let rn = |f: f32| -> u16 {
        if f16 {
            astral_quant::f32_to_f16(f.clamp(-65504.0, 65504.0))
        } else {
            rnb(f)
        }
    };
    let wide = |b: &[u16]| b.iter().map(|v| if f16 { astral_quant::f16_to_f32(*v) } else { f32::from_bits(u32::from(*v) << 16) }).collect::<Vec<f32>>();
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
        g.set_stream_f16(f16);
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
            stream.synchronize()?;
            let (ia, ib, ja, jb) = (ia.to_vec()?, ib.to_vec()?, ja.to_vec()?, jb.to_vec()?);
            let ((aq, ad), (bq, bd)) = (qa.to_host()?, qb.to_host()?);
            let same_q = aq == bq && bits(&ad, &bd) && qa.f16_to_host()? == qb.f16_to_host()?;
            mix_ok.push(bits(&ia, &ib) && bits(&ja, &jb) && same_q && ib.iter().filter(|v| **v != 0.0).count() > ib.len() / 2);
        }
        g.set_hc_mix2(false);
        g.set_hc_mix64(false);
        stream.synchronize()?;
        let (na, nb, ga, gb, la, lb) = (na.to_vec()?, nb.to_vec()?, ga.to_vec()?, gb.to_vec()?, la.to_vec()?, lb.to_vec()?);
        let readers = bits(&na, &nb) && bits(&ga, &gb) && bits(&la, &lb) && nb.iter().filter(|v| **v != 0.0).count() > nb.len() / 2;
        out.push(exact(
            if f16 { "astral_q4_rms_groups_2048_h" } else { "astral_q4_rms_groups_2048_b" },
            format!("{nt} rows: rms_groups, ple_gate, dz GEMM (mn / mw / mwr) and lazy mixes (mix1 / mix2 / mix64, plain and into) on {fmt} streams bit for bit the f32 kernels on the widened values"),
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
        // The BF16 embedding rows in the stream format (BF16: copied).
        let emb = eb.to_vec()? == (0..nt * c).map(|i| rn(f32::from_bits(u32::from(e[(i / c) * h + i % h]) << 16))).collect::<Vec<u16>>();
        let add = rounded(&aa.to_vec()?, &ab.to_vec()?);
        let inj = rounded(&ha.to_vec()?, &hb.to_vec()?);
        let vb = vb.to_vec()?;
        let inv1 = la1 && lb1 && rounded(&va.to_vec()?, &vb) && close(&ivb.to_vec()?, &rms_ref(&wide(&vb), nt));
        let cb = cb.to_vec()?;
        let inv2 = la2 && lb2 && rounded(&ca.to_vec()?, &cb) && close(&icb.to_vec()?, &rms_ref(&wide(&cb), nt));
        out.push(exact(
            if f16 { "astral_q4_hc_inject_inv_2048_h" } else { "astral_q4_hc_inject_inv_2048_b" },
            format!("{nt} rows: embed_streams, add, hc_inject, hc_inject_inv and moe_combine_inject_inv on {fmt} streams store the f32 results rounded to nearest even, 1 / rms of the stored streams"),
            emb && add && inj && inv1 && inv2,
            Some(format!("embed {emb}, add {add}, inject {inj}, inject_inv {inv1}, combine_inject_inv {inv2}")),
        ));
    }
    Ok(())
}

fn qx_share_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
    }
    Ok(())
}

/// L1 (v3.0.425) ASTRAL_Q4_ROUTER_FUSE: `astral_q4_router_fused_r{4,8}` bit for bit the BF16 router GEMV (`launch_ids`, warp a
/// row) + `router` (fast_small) + `quantize` of the same rows: logits, ids, weights, int8 values and scales, 1 to 8 tokens at
/// 128 and 256 experts over 2048, top 8; each case launches twice (the counter is set back by the kernel), with timing. The
/// `ASTRAL_Q4_ROUTER_FUSE=2` kernels (`astral_q4_router_fused_x{4,8}`, picks by warp reductions) must give the same bits too,
/// also on a 256-expert router whose second half repeats rows of the first (equal logits: the smallest index wins).
fn router_fused_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
    Ok(())
}

/// L1 (v3.0.427, ASTRAL_Q4_HEAD=nvfp4): `astral_gemv_nvfp4_tc` against the f64 product of the dequantised NVFP4 planes, every slot of
/// 1- to 8-token launches bit for bit the 11-token launch's (two launches of 8 and 3), the planes independent of the quantiser's
/// threads and the tiles' round trip; with the GPU time of the 248,320-row shape against the Q8_0 GEMV.
fn head_tc_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
fn head_split_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
fn bf16_mma_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
    // L4 (v3.0.446): the staged form against astral_gemv_bf16_mma, bit for bit.
    let mut g = g;
    let mut st_diff = 0usize;
    for (n, k) in [(260usize, 8192usize), (40, 4096)] {
        let raw = random_ggml(&mut rng, GemvType::Bf16, 1, n, k);
        let m = GemvMatrix::upload(ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], None)?;
        for t in [1usize, 2, 3, 5, 8] {
            let mut ys = Vec::new();
            for stage in [false, true] {
                g.set_mma_stage(stage);
                let mut y1 = DeviceBuffer::<f32>::zeroed(ctx, t * n)?;
                g.launch_bf16_mma(&stream, &m, &dx, k as u32, &mut y1, t as u32)?;
                stream.synchronize()?;
                ys.push(y1.to_vec()?);
            }
            st_diff += bits(&ys[0], &ys[1]);
        }
    }
    g.set_mma_stage(false);
    out.push(exact("astral_gemv_bf16_mma_st", "bf16 n260 k8192 and n40 k4096, 1 to 8 tokens: the staged form bit for bit".to_string(), st_diff == 0, Some(format!("values differing {st_diff}"))));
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
fn q6_dense_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
    // L4 (v3.0.442 / v3.0.443, B class): astral_gemv_q6_mma (8 warps; 16 / 32 under ASTRAL_Q4_Q6MMA_WIDE) against launch_ids at 1 to 8 tokens (relative rms error, f16 activations) and
    // launch invariance (each token's row the same bits at every width), on the matrix and on its first 1025 rows (a partial
    // block of 16 rows).
    {
        let kb2 = k / 32 * 2;
        let m6t = GemvMatrix::upload_q6(ctx, 1025, k as u32, &astral_quant::pack_q6_rows(&qs[..1025 * k], 1025, k)?, &sc[..1025 * kb2])?;
        let (mut worst, mut var) = (0f64, 0usize);
        for (wide, mm6, nn) in [(false, &m6, n), (false, &m6t, 1025usize), (true, &m6, n), (true, &m6t, 1025usize)] {
            g.set_q6_mma_wide(wide);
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
        // L4 (v3.0.446): the staged form against the 8-warp form, bit for bit.
        let mut st_diff = 0usize;
        for (mm6, nn) in [(&m6, n), (&m6t, 1025usize)] {
            for t in [1usize, 2, 3, 5, 8] {
                let mut ys = Vec::new();
                for stage in [false, true] {
                    g.set_mma_stage(stage);
                    let mut y1 = DeviceBuffer::<f32>::zeroed(ctx, t * nn)?;
                    g.launch_q6_mma(&stream, mm6, &dx, k as u32, &mut y1, t as u32)?;
                    stream.synchronize()?;
                    ys.push(y1.to_vec()?);
                }
                st_diff += bits(&ys[0], &ys[1]);
            }
        }
        g.set_mma_stage(false);
        out.push(exact(
            "astral_gemv_q6_mma_st",
            format!("six-bit n{n} and n1025 k{k}, 1 to 8 tokens: the staged form against astral_gemv_q6_mma bit for bit"),
            st_diff == 0,
            Some(format!("values differing {st_diff}")),
        ));
        out.push(exact(
            "astral_gemv_q6_mma",
            format!("six-bit n{n} and n1025 k{k}, 8 warps and ASTRAL_Q4_Q6MMA_WIDE (16 / 32), 1 to 8 tokens: relative rms error vs launch_ids < 2e-3, every width the same bits"),
            worst < 2e-3 && var == 0,
            Some(format!("worst relative rms error {worst:.3e}, values differing across widths {var}")),
        ));
        g.set_q6_mma_wide(false);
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
fn comb_inj_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// Q4-21 ASTRAL_Q4_IQ_SWQ: `astral_gemm_*_s8_t128s` (gate_up GEMM with SwiGLU + per-32 quantisation in its epilogue) bit for bit
/// `launch_mma` (t128w) then `astral_qw_swiglu_q8`: int8 values and scales of the down GEMM's activations, 2,200 slots over 8
/// experts (no split K), IQ3_S / IQ3_XXS / IQ2_XXS (and, with `set_iq_lb`, IQ2_XS / IQ2_S / IQ1_M) gate_up of 2 x 512 rows over
/// 2048, with timing.
fn iq_swq_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    use astral_kernels::qwen::QwenOps;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_iq_s8(true);
    g.set_iq_t128(true);
    g.set_iq_raw(true);
    g.set_iq_w8(true);
    g.set_iq_lb(true);
    let qw = QwenOps::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x5A9);
    let (mats, inter, k, slots) = (8usize, 512usize, 2048usize, 2200usize);
    for ty in [GemvType::Iq3S, GemvType::Iq3Xxs, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq1M] {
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
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_IQ_T256: the IQ int8 kernels over items of up to 256 tokens on 16 warps (`astral_gemm_*_s8_t256w` / `_t256s`) bit
/// for bit the 128-token, 8-warp ones (t128w / t128s), on the six IQ types at Qwen4's expert shapes (gate_up 2 x 512 x 2048, also
/// with the SwiGLU epilogue, and down 2048 x 512), 6,000 slots over 16 experts, with timing.
fn iq_t256_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    g.set_iq_s8(true);
    g.set_iq_t128(true);
    g.set_iq_raw(true);
    g.set_iq_w8(true);
    g.set_iq_lb(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x7256);
    let (mats, slots) = (16usize, 6000usize);
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    for ty in [GemvType::Iq3S, GemvType::Iq3Xxs, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq1M] {
        for (n, k) in [(1024usize, 2048usize), (2048, 512)] {
            let ids: Vec<i32> = (0..slots).map(|_| (rng.next_u64() % mats as u64) as i32).collect();
            let raw = random_ggml(&mut rng, ty, mats, n, k);
            let m = GemvMatrix::upload(ctx, ty, n as u32, k as u32, mats as u32, &raw, &[], None)?;
            let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(slots * k, 1.0))?;
            let dids = DeviceBuffer::from_slice(ctx, &ids)?;
            let (mut order, mut start) = (DeviceBuffer::<i32>::zeroed(ctx, slots)?, DeviceBuffer::<i32>::zeroed(ctx, mats + 1)?);
            let mut qx = QAct::with_f16(ctx, k as u32, slots as u32)?;
            g.sort_slots(&stream, &dids, mats as u32, &mut order, &mut start)?;
            g.quantize(&stream, &dx, k as u32, slots as u32, &mut qx)?;
            // Per item size: (tokens, y, us, fused, SwiGLU int8 + scales, us).
            let mut res = Vec::new();
            for wide in [false, true] {
                g.set_iq_t256(wide);
                let tok = g.iq_s8_tok(&m);
                let max_items = mats + slots.div_ceil(tok as usize);
                let (mut items, mut idx) = (DeviceBuffer::<u32>::zeroed(ctx, 3 * max_items)?, DeviceBuffer::<u32>::zeroed(ctx, slots)?);
                let ni = g.moe_mma_items_tok(&stream, &order, &start, slots as u32, mats as u32, &mut items, &mut idx, tok)?;
                let mut y = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
                let mut qa = QAct::with_f16(ctx, (n / 2) as u32, slots as u32)?;
                let ev: Vec<Event> = (0..3).map(|_| Event::new(ctx)).collect::<Result<_>>()?;
                ev[0].record(&stream)?;
                for _ in 0..10 {
                    g.launch_mma(&stream, &m, &qx, slots as u32, &mut y, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
                }
                ev[1].record(&stream)?;
                let mut fused = n == 1024;
                if fused {
                    for _ in 0..10 {
                        fused &= g.launch_mma_swq(&stream, &m, &qx, slots as u32, &mut qa, slots as u32, &items, ni, &idx, &idx, slots as u32)?;
                    }
                }
                ev[2].record(&stream)?;
                stream.synchronize()?;
                let us = |a: usize| -> Result<f64> { Ok(f64::from(ev[a].elapsed_ms(&ev[a + 1])?) * 100.0) };
                res.push((tok, y.to_vec()?, us(0)?, fused, qa.to_host()?, us(1)?));
            }
            g.set_iq_t256(false);
            let (a, b) = (&res[0], &res[1]);
            let nz = b.1.iter().filter(|v| **v != 0.0).count() > b.1.len() / 2;
            out.push(exact(
                "astral_gemm_iq_s8_t256w",
                format!("{ty:?} n{n} k{k}, {slots} slots over {mats} experts: items of {} bit for bit items of {}", b.0, a.0),
                b.0 == 256 && a.0 == 128 && nz && bits(&a.1, &b.1),
                Some(format!("{:.1} us vs {:.1} us", b.2, a.2)),
            ));
            if n == 1024 {
                let nq = slots * n / 2;
                let ((aq, ad), (bq, bd)) = (&a.4, &b.4);
                let same = a.3 && b.3 && aq[..nq] == bq[..nq] && bits(&ad[..nq / 32], &bd[..nq / 32]);
                out.push(exact(
                    "astral_gemm_iq_s8_t256s",
                    format!("{ty:?} gate_up 2 x 512 x {k}, {slots} slots: SwiGLU-quantised epilogue at 256 tokens bit for bit 128"),
                    same,
                    Some(format!("fused {} / {}; {:.1} us vs {:.1} us", b.3, a.3, b.5, a.5)),
                ));
            }
        }
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_BF16_M: `astral_gemm_bf16_f16_m` (64 x 64 tiles) bit for bit against `astral_gemm_bf16_f16_l` (128 x 128) through
/// [`Gemv::launch_tf32`], on small grids (where _m is taken) with partial tiles in both dimensions.
fn bf16_m_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
fn q8_s8_l_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
        // Q4-21: 2 and 4 Q8_0 blocks per pipeline stage, bit for bit the one-block kernel; GPU time of 10 launches each.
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
        for ks in [2u32, 4] {
            g.set_s8_ks(ks)?;
            let mut y2 = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
            g.launch_q8_s8_l(&stream, &m, &qa, nt as u32, &mut y2)?;
            stream.synchronize()?;
            let c = y2.to_vec()?;
            let same2 = c.iter().zip(&b).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
            let tk = time(&g, &mut y2)?;
            out.push(exact(
                if ks == 2 { "astral_gemm_q8_0_s8_k2" } else { "astral_gemm_q8_0_s8_k4" },
                format!("Q8_0 n{n} k{k} t{nt} scale {scaled}: bit-identical to astral_gemm_q8_0_s8_l"),
                same2 == b.len(),
                Some(format!("{same2} of {} equal; {tk:.1} us vs {t1:.1} us", b.len())),
            ));
        }
        g.set_s8_ks(1)?;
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
        // Q4-21 ASTRAL_Q4_S8_LW (64- / 128-byte row runs per stage) and S8_LWS (3 / 4 pipeline stages), K % 256: bit for bit
        // astral_gemm_q8_0_s8_l.
        for (lw, lws) in [(1u8, 0u8), (2, 0), (4, 0), (1, 3), (1, 4), (6, 0)].into_iter().filter(|_| k % 256 == 0) {
            g.set_s8_lw(lw);
            g.set_s8_lws(lws);
            let mut y4 = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
            g.launch_q8_s8_l(&stream, &m, &qa, nt as u32, &mut y4)?;
            stream.synchronize()?;
            let c4 = y4.to_vec()?;
            let same4 = c4.iter().zip(&b).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
            let tw = time(&g, &mut y4)?;
            g.set_s8_lw(0);
            g.set_s8_lws(0);
            out.push(exact(
                match (lw, lws) {
                    (1, 0) => "astral_gemm_q8_0_s8_lw",
                    (2, _) => "astral_gemm_q8_0_s8_lw2",
                    (4, _) => "astral_gemm_q8_0_s8_lw4",
                    (6, _) => "astral_gemm_q8_0_s8_lwn",
                    (_, 3) => "astral_gemm_q8_0_s8_lws3",
                    _ => "astral_gemm_q8_0_s8_lws4",
                },
                format!("Q8_0 n{n} k{k} t{nt} scale {scaled}: bit-identical to astral_gemm_q8_0_s8_l"),
                same4 == b.len(),
                Some(format!("{same4} of {} equal; {tw:.1} us vs lc {tc:.1} us vs {t1:.1} us", b.len())),
            ));
        }
    }
    Ok(())
}

/// Q4-21 ASTRAL_Q4_DENSE=q8b: `Gemv::quantize_b128` against a host reference (one scale per 128 values, round to nearest even),
/// and `Gemv::launch_q8_s8_l` on a b128 matrix (`astral_gemm_q8_0_s8_g4` / `_g2`) against an f64 reference from the same int8
/// values and scales (P1: int32 sums of 4 / 2 blocks); GPU times against `astral_gemm_q8_0_s8_l` on the same planes.
fn q8_s8_b128_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let mut g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0xB128);
    for &(n, k, nt) in &[(1088usize, 2048usize, 305usize), (4096, 2048, 2048)] {
        let mut raw = random_ggml(&mut rng, GemvType::Q8_0, 1, n, k);
        // one scale per 128 values: every block takes its group's first scale
        for row in raw.chunks_exact_mut(k / 32 * 34) {
            for grp in row.as_chunks_mut::<{ 4 * 34 }>().0 {
                let d = [grp[0], grp[1]];
                for b in 1..4 {
                    grp[b * 34..b * 34 + 2].copy_from_slice(&d);
                }
            }
        }
        let (qs, aux) = astral_quant::repack_q8_0(&raw)?;
        let mut m = GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &aux, None)?;
        let x = rng.vec_f32(nt * k, 1.0);
        let dx = DeviceBuffer::from_slice(ctx, &x)?;
        let mut qa = QAct::new(ctx, k as u32, nt as u32)?;
        g.quantize_b128(&stream, &dx, k as u32, nt as u32, &mut qa)?;
        stream.synchronize()?;
        let (xq, xd) = qa.to_host()?;
        let mut qbad = 0usize;
        for t in 0..nt {
            for grp in 0..k / 128 {
                let v = &x[t * k + grp * 128..t * k + grp * 128 + 128];
                let a = v.iter().fold(0f32, |a, x| a.max(x.abs()));
                let d = a * (1.0 / 127.0);
                for b in 0..4 {
                    if xd[t * (k / 32) + grp * 4 + b].to_bits() != d.to_bits() {
                        qbad += 1;
                    }
                }
                for (i, &f) in v.iter().enumerate() {
                    let q = if a == 0.0 { 0 } else { (f / d).round_ties_even() as i32 };
                    if i32::from(xq[t * k + grp * 128 + i]) != q {
                        qbad += 1;
                    }
                }
            }
        }
        out.push(exact("astral_quantize_x_q8_b128", format!("k{k} t{nt}: values and scales vs host"), qbad == 0, Some(format!("{qbad} mismatches"))));
        // f64 reference for the first 64 tokens
        let rows_ref = nt.min(64);
        let per = k / 32;
        let mut want = vec![0f32; rows_ref * n];
        for t in 0..rows_ref {
            for c in 0..n {
                let blk = &raw[c * per * 34..(c + 1) * per * 34];
                let mut s = 0f64;
                for b in 0..per {
                    let dw = f64::from(astral_quant::f16_to_f32(u16::from_le_bytes([blk[b * 34], blk[b * 34 + 1]])));
                    let mut dot = 0i64;
                    for i in 0..32 {
                        dot += i64::from(blk[b * 34 + 2 + i] as i8) * i64::from(xq[t * k + b * 32 + i]);
                    }
                    s += dot as f64 * dw * f64::from(xd[t * per + b]);
                }
                want[t * n + c] = s as f32;
            }
        }
        let mut times = Vec::new();
        for kg in [4u32, 2, 0] {
            m.b128 = kg != 0;
            if kg != 0 {
                g.set_s8_g(kg)?;
            }
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, nt * n)?;
            g.launch_q8_s8_l(&stream, &m, &qa, nt as u32, &mut y)?;
            stream.synchronize()?;
            let got = y.to_vec()?;
            let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
            e0.record(&stream)?;
            for _ in 0..10 {
                g.launch_q8_s8_l(&stream, &m, &qa, nt as u32, &mut y)?;
            }
            e1.record(&stream)?;
            stream.synchronize()?;
            times.push(f64::from(e0.elapsed_ms(&e1)?) * 100.0);
            if kg != 0 {
                let error = compare(&got[..rows_ref * n], &want);
                out.push(CaseResult {
                    kernel: if kg == 4 { "astral_gemm_q8_0_s8_g4" } else { "astral_gemm_q8_0_s8_g2" },
                    case: format!("b128 Q8_0 n{n} k{k} t{nt}: first {rows_ref} tokens vs f64 reference"),
                    pass: error.max_scaled <= 3e-5,
                    error,
                    tolerance: 3e-5,
                    info: None,
                });
            }
        }
        if let Some(last) = out.last_mut() {
            last.info = Some(format!("GPU us: g4 {:.1}, g2 {:.1}, s8_l {:.1}", times[0], times[1], times[2]));
        }
    }
    g.set_s8_g(4)?;
    // Diagnostic (always passes): mma.sync throughput alone, 256 blocks of 8 warps x 8 chains x 4096 steps.
    let mut o = DeviceBuffer::<f32>::zeroed(ctx, 256 * 256)?;
    let mut tm = Vec::new();
    for mode in 0..4u32 {
        g.bench_mma(&stream, mode, 64, 256, &mut o)?;
        stream.synchronize()?;
        let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
        e0.record(&stream)?;
        g.bench_mma(&stream, mode, 4096, 256, &mut o)?;
        e1.record(&stream)?;
        stream.synchronize()?;
        let ms = f64::from(e0.elapsed_ms(&e1)?);
        let macs = if mode == 1 || mode == 2 { 16.0 * 8.0 * 16.0 } else { 16.0 * 8.0 * 32.0 } * 256.0 * 8.0 * 8.0 * 4096.0;
        tm.push(format!("{} {:.1} TMAC/s", ["s8 k32", "f16 f32-sum", "f16 f16-sum", "e4m3 f32-sum"][mode as usize], macs / ms / 1e9));
    }
    out.push(exact("astral_bench_mma", "mma.sync throughput (diagnostic)".into(), true, Some(tm.join(", "))));
    Ok(())
}

/// K22-E: `Gemv::launch_q8_mma4` (128 x 128 tile) against `Gemv::launch_mma` (mma3) bit for bit, on
/// shapes where mma3 does not split K ((n / 64) x 64-token items >= 256, so `q8_mma4_exact` holds):
/// full and partial 128-token items (600 = 4 x 128 + 88, 305 = 2 x 128 + 49 tokens) and a permuted
/// output row map, so a wrong token or row index shows.
fn q8_mma4_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
fn f16acc_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// `astral_ink_sample`: frequencies over 262144 positions of one 24-token distribution against the
/// exact probabilities (chi-square, limit at p = 1e-6 for the kept tokens), with the same counts
/// against a wrong temperature / top_p as the control that must fail; greedy and repeat behaviour.
fn sample_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::inkling::InklingOps;
    let reg = KernelRegistry::load(ctx)?;
    let ops = InklingOps::new(&reg)?;
    let st = Stream::new(ctx)?;
    let (n, rows, iters) = (24usize, 4096usize, 64usize);
    let one: Vec<f32> = (0..n).map(|i| 5.0 - 0.17 * ((i * 7) % n) as f32).collect();
    let x: Vec<f32> = (0..rows).flat_map(|_| one.iter().copied()).collect();
    let dx = DeviceBuffer::from_slice(ctx, &x)?;
    let probs = |t: f64, top_p: f64| -> Vec<f64> {
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&a, &b| one[b].total_cmp(&one[a]));
        let w: Vec<f64> = one.iter().map(|&v| ((v as f64 - 5.0) / t).exp()).collect();
        let z: f64 = w.iter().sum();
        let mut p = vec![0.0; n];
        let mut mass = 0.0;
        for i in ord {
            if mass >= top_p * z {
                break;
            }
            p[i] = w[i];
            mass += w[i];
        }
        p.iter().map(|v| v / mass).collect()
    };
    let run = |t: f32, top_p: f32, seed: u64| -> Result<Vec<i32>> {
        let prm = DeviceBuffer::from_slice(ctx, &[if t > 0.0 { (1.0 / t).to_bits() } else { 0 }, top_p.to_bits(), seed as u32, (seed >> 32) as u32])?;
        let mut all = Vec::new();
        for i in 0..iters {
            let pos = DeviceBuffer::from_slice(ctx, &[(i * rows) as i32])?;
            let mut o = DeviceBuffer::from_slice(ctx, &vec![-1i32; rows])?;
            ops.sample(&st, &dx, n as u32, n as u32, rows as u32, &prm, &pos, 0, &mut o)?;
            st.synchronize()?;
            all.extend(o.to_vec()?);
        }
        Ok(all)
    };
    let chi2 = |s: &[i32], p: &[f64]| -> f64 {
        let mut c = vec![0f64; n];
        for &t in s {
            if t < 0 || t as usize >= n {
                return f64::INFINITY;
            }
            c[t as usize] += 1.0;
        }
        let total = s.len() as f64;
        c.iter()
            .zip(p)
            .map(|(&o, &q)| {
                if q == 0.0 {
                    if o > 0.0 {
                        f64::INFINITY
                    } else {
                        0.0
                    }
                } else {
                    (o - total * q).powi(2) / (total * q)
                }
            })
            .sum()
    };
    for (t, top_p) in [(1.0f32, 1.0f32), (0.7, 1.0), (1.3, 0.8), (0.8, 0.35)] {
        let s = run(t, top_p, 0x1234_5678_9abc)?;
        let good = chi2(&s, &probs(t as f64, top_p as f64));
        // Wilson-Hilferty quantile.
        let df = probs(t as f64, top_p as f64).iter().filter(|&&q| q > 0.0).count().saturating_sub(1).max(1) as f64;
        let lim = df * (1.0 - 2.0 / (9.0 * df) + 4.753 * (2.0 / (9.0 * df)).sqrt()).powi(3);
        let wrong = chi2(&s, &probs(t as f64 * 1.15, top_p as f64)).min(chi2(&s, &probs(t as f64, (top_p as f64 * 0.8).min(0.8))));
        out.push(exact("astral_ink_sample", format!("T {t} top_p {top_p}"), good < lim && wrong > lim, Some(format!("chi2 {good:.1}, control {wrong:.1}, limit {lim:.1}"))));
    }
    let (a, b, c) = (run(1.0, 1.0, 5)?, run(1.0, 1.0, 5)?, run(1.0, 1.0, 6)?);
    let (d, g) = (run(1.0, 1.0, 5 | 1 << 40)?, run(0.0, 1.0, 5)?);
    out.push(exact("astral_ink_sample", "seed repeats / differs, greedy untouched".into(), a == b && a != c && a != d && g.iter().all(|&t| t == -1), None));
    // At seed 5 and position 1, the old cutoff samples an excluded token in both
    // near-tie rows. The two-survivor case catches a fix limited to the top token.
    for (case, logits, p, expected) in [
        ("top_p near tie, one survivor", &[0.0f32, -1e-7, -10.0][..], 0.25f32, 0),
        ("top_p near tie, two survivors", &[0.0, -1e-7, -2e-7, -10.0][..], 0.5, 1),
        ("top_p separated control", &[0.0, -0.01, -0.02, -10.0][..], 0.5, 1),
        ("top_p exact cutoff tie is retained", &[0.0, -0.01, -0.01, -10.0][..], 0.5, 2),
    ] {
        let n = logits.len() as u32;
        let x = DeviceBuffer::from_slice(ctx, logits)?;
        let prm = DeviceBuffer::from_slice(ctx, &[1.0f32.to_bits(), p.to_bits(), 5, 0])?;
        let pos = DeviceBuffer::from_slice(ctx, &[0i32])?;
        let mut pick = DeviceBuffer::from_slice(ctx, &[-1i32])?;
        ops.sample(&st, &x, n, n, 1, &prm, &pos, 0, &mut pick)?;
        st.synchronize()?;
        let actual = pick.to_vec()?[0];
        out.push(exact("astral_ink_sample", case.into(), actual == expected, Some(format!("expected {expected}, got {actual}"))));
    }
    Ok(())
}

/// `astral_df2_select` with C1K (T54). With zero codebooks and no softcap the selector's scores are
/// the 16 candidates' unary values, so drafting at temperature rho * T must give exactly the token
/// `astral_ink_sample` draws at the same position from logits unary / rho (the same Philox-Gumbel
/// noise; rho 1 and 0.5 keep the keys bit-identical), for every row and anchor; chance is the
/// selector softmax at the pick. Controls: the target with another seed must disagree, and a
/// greedy prm, rho 0 or no C1K must give the greedy path bit for bit.
fn df2_select_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_gpu::Dev;
    use astral_kernels::dspark::{DevIndex, DsparkOps, DF2_TOPK};
    use astral_kernels::inkling::InklingOps;
    let reg = KernelRegistry::load(ctx)?;
    let (dops, iops) = (DsparkOps::new(&reg)?, InklingOps::new(&reg)?);
    let st = Stream::new(ctx)?;
    let (k, kn, rank) = (7usize, DF2_TOPK as usize, 32usize);
    let vocab = kn as u32;
    let ids: Vec<i32> = (0..kn).map(|j| ((j * 5 + 3) % kn) as i32).collect();
    let unary: Vec<f32> = (0..kn).map(|j| 1.5 - 0.21 * j as f32 + 0.05 * ((j * 3) % 4) as f32).collect();
    let cand_i = DeviceBuffer::from_slice(ctx, &ids.repeat(k))?;
    let cand_v = DeviceBuffer::from_slice(ctx, &unary.repeat(k))?;
    let gate = DeviceBuffer::<f32>::zeroed(ctx, k * rank)?;
    let code = DeviceBuffer::<u16>::zeroed(ctx, kn * rank)?;
    let prm_of = |t: f32, seed: u64| DeviceBuffer::from_slice(ctx, &[if t > 0.0 { (1.0 / t).to_bits() } else { 0 }, 1.0f32.to_bits(), seed as u32, (seed >> 32) as u32]);
    // Draft t of the anchor at position a is the token for position a + t.
    let draft = |prm: Option<&DeviceBuffer<u32>>, rho: f32, anchor: i32| -> Result<(Vec<i32>, Vec<f32>)> {
        let token = DeviceBuffer::from_slice(ctx, &vec![ids[0]; k + 1])?;
        let info = DeviceBuffer::from_slice(ctx, &[0i32, 0, anchor, 0])?;
        let mut chance = DeviceBuffer::<f32>::zeroed(ctx, k)?;
        let c1k = match prm {
            Some(p) => Some((p as &dyn Dev<u32>, DevIndex::of(&info, 2)?, rho)),
            None => None,
        };
        dops.df2_select(&st, &cand_i, &cand_v, &gate, &code, &code, rank as u32, vocab, &token, k as u32, 0.0, &mut chance, c1k)?;
        st.synchronize()?;
        Ok((token.to_vec()?[1..].to_vec(), chance.to_vec()?))
    };
    // The target's samples for rows 0..k (row r: position anchor + r + 1) from logits by token id.
    let sample = |x: &DeviceBuffer<f32>, prm: &DeviceBuffer<u32>, anchor: i32| -> Result<Vec<i32>> {
        let pos = DeviceBuffer::from_slice(ctx, &[anchor])?;
        let mut o = DeviceBuffer::from_slice(ctx, &vec![-1i32; k])?;
        iops.sample(&st, x, vocab, vocab, k as u32, prm, &pos, 0, &mut o)?;
        st.synchronize()?;
        o.to_vec()
    };
    let umax = unary.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = unary.iter().map(|&u| ((u - umax) as f64).exp()).sum();
    for (t, rho) in [(1.0f32, 1.0f32), (0.7, 1.0), (1.0, 0.5), (0.7, 0.5)] {
        let mut x = vec![0f32; kn];
        for (j, &id) in ids.iter().enumerate() {
            x[id as usize] = unary[j] / rho;
        }
        let x = DeviceBuffer::from_slice(ctx, &x.repeat(k))?;
        let (prm, other) = (prm_of(t, 42)?, prm_of(t, 43)?);
        let (mut same, mut ctrl, mut total, mut moved, mut chance_ok) = (0usize, 0usize, 0usize, 0usize, true);
        for a in (0..512).map(|i| 1000 + 7 * i) {
            let (d, ch) = draft(Some(&prm), rho, a)?;
            let (s, s2) = (sample(&x, &prm, a)?, sample(&x, &other, a)?);
            same += d.iter().zip(&s).filter(|(p, q)| p == q).count();
            ctrl += d.iter().zip(&s2).filter(|(p, q)| p == q).count();
            total += k;
            moved += d.iter().filter(|&&v| v != ids[0]).count();
            for (tok, c) in d.iter().zip(&ch) {
                let want = ids.iter().position(|v| v == tok).map_or(f64::NAN, |j| ((unary[j] - umax) as f64).exp() / z);
                chance_ok &= ((*c as f64) - want).abs() <= 1e-4 * want;
            }
        }
        let pass = same == total && ctrl < total * 9 / 10 && moved > 0 && chance_ok;
        out.push(exact(
            "astral_df2_select",
            format!("C1K T {t} rho {rho}: draft == target sample"),
            pass,
            Some(format!("{same}/{total}, other seed {ctrl}/{total}, non-greedy {moved}, chance {chance_ok}")),
        ));
    }
    let greedy = draft(None, 0.0, 1000)?;
    let (g0, g1) = (prm_of(0.0, 42)?, prm_of(1.0, 42)?);
    let pass = greedy.0.iter().all(|&v| v == ids[0]) && draft(Some(&g0), 0.75, 1000)? == greedy && draft(Some(&g1), 0.0, 1000)? == greedy;
    out.push(exact("astral_df2_select", "greedy: no C1K, greedy prm and rho 0 agree bit for bit".into(), pass, None));
    Ok(())
}

/// `astral_dsp_accept` then `astral_dsp_conv_commit` (KVX-03a). For k = 1..7 drafts with the first
/// j matching (j = 0..k), accept must emit [j + 1, the j drafts, the target's pick after them], put
/// that pick in token[0], set info = [n, j, n + j + 1] and pos = n + j + 1. conv_commit must then
/// leave, in every channel of two table entries of different widths (one launch), the last three
/// inputs of the channel's time series [old state; history rows 0..=j]. Values encode (entry,
/// channel, time), so the oracle needs no index arithmetic. A second round from the committed
/// state (j2 = k - j) must give the last three inputs over both rounds. Negative controls on the
/// device: committing j rows (anchor left out) must miss the oracle in every case, and committing
/// all k + 1 rows in every case with j < k.
fn dsp_commit_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_gpu::Dev;
    use astral_kernels::dspark::DsparkOps;
    let reg = KernelRegistry::load(ctx)?;
    let dops = DsparkOps::new(&reg)?;
    let st = Stream::new(ctx)?;
    // 300 channels span two 256-thread blocks.
    let widths = [5usize, 300];
    let val = |e: usize, c: usize, t: i64| (e * 1_000_000 + c * 1_000) as f32 + (t + 100) as f32;
    // State after `total` inputs: per channel the inputs at times total - 3 .. total - 1 (times -3..-1 are the old state).
    let state_at = |e: usize, w: usize, total: i64| -> Vec<f32> { (0..w).flat_map(|c| (0..3i64).map(move |i| val(e, c, total - 3 + i))).collect() };
    let hist_from = |e: usize, w: usize, rows: usize, t0: i64| -> Vec<f32> { (0..rows).flat_map(|r| (0..w).map(move |c| val(e, c, t0 + r as i64))).collect() };
    let fresh = || -> Result<Vec<DeviceBuffer<f32>>> { widths.iter().enumerate().map(|(e, &w)| DeviceBuffer::from_slice(ctx, &state_at(e, w, 0))).collect() };
    // One round on `states`: accept k drafts of which the first j match, then commit. `commit_j`
    // replaces info[1] for the commit (negative controls). Returns (accept as expected, states).
    let round = |states: &[DeviceBuffer<f32>], k: usize, j: usize, n: i32, t0: i64, commit_j: Option<i32>| -> Result<(bool, Vec<Vec<f32>>)> {
        let hist: Vec<DeviceBuffer<f32>> = widths.iter().enumerate().map(|(e, &w)| DeviceBuffer::from_slice(ctx, &hist_from(e, w, k + 1, t0))).collect::<Result<_>>()?;
        let table: Vec<u64> = states.iter().zip(&hist).zip(widths).flat_map(|((s, h), w)| [s.dptr(), h.dptr(), w as u64]).collect();
        let table = DeviceBuffer::from_slice(ctx, &table)?;
        let next_all: Vec<i32> = (0..=k as i32).map(|i| 500 + 3 * i).collect();
        let mut tok = vec![7i32; k + 1];
        for (i, &v) in next_all[..k].iter().enumerate() {
            tok[1 + i] = if i < j { v } else { v + 1 };
        }
        let next_b = DeviceBuffer::from_slice(ctx, &next_all)?;
        let mut token = DeviceBuffer::from_slice(ctx, &tok)?;
        let mut outb = DeviceBuffer::from_slice(ctx, &vec![-1i32; k + 2])?;
        let mut info = DeviceBuffer::from_slice(ctx, &[-1i32; 3])?;
        let mut pos = DeviceBuffer::from_slice(ctx, &[n])?;
        dops.accept(&st, &next_b, &mut token, k as u32, &mut outb, &mut info, &mut pos, None)?;
        st.synchronize()?;
        let (o, tk, inf, p) = (outb.to_vec()?, token.to_vec()?, info.to_vec()?, pos.to_vec()?);
        let mut want = vec![j as i32 + 1];
        want.extend_from_slice(&tok[1..=j]);
        want.push(next_all[j]);
        let ok = o[..j + 2] == want[..] && o[j + 2..].iter().all(|&v| v == -1) && tk[0] == next_all[j] && inf == [n, j as i32, n + j as i32 + 1] && p == [n + j as i32 + 1];
        let commit_info = match commit_j {
            Some(x) => DeviceBuffer::from_slice(ctx, &[n, x, 0])?,
            None => info,
        };
        dops.conv_commit(&st, &table, widths.len() as u32, 300, &commit_info)?;
        st.synchronize()?;
        Ok((ok, states.iter().map(|s| s.to_vec()).collect::<Result<_>>()?))
    };
    // Two rounds of at most 8 positions each stay below the KV8 context limit of 205,824.
    let n0 = 205_807i32;
    let (mut cases, mut acc_ok, mut r1_ok, mut r2_ok, mut omit_hit, mut all_hit, mut all_need) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for k in 1..=7usize {
        for j in 0..=k {
            cases += 1;
            let t1 = j as i64 + 1;
            let states = fresh()?;
            let (a1, s1) = round(&states, k, j, n0, 0, None)?;
            r1_ok += widths.iter().enumerate().all(|(e, &w)| s1[e] == state_at(e, w, t1)) as usize;
            let j2 = k - j;
            let (a2, s2) = round(&states, k, j2, n0 + j as i32 + 1, t1, None)?;
            r2_ok += widths.iter().enumerate().all(|(e, &w)| s2[e] == state_at(e, w, t1 + j2 as i64 + 1)) as usize;
            acc_ok += (a1 && a2) as usize;
            let (_, so) = round(&fresh()?, k, j, n0, 0, Some(j as i32 - 1))?;
            omit_hit += widths.iter().enumerate().any(|(e, &w)| so[e] != state_at(e, w, t1)) as usize;
            if j < k {
                all_need += 1;
                let (_, sa) = round(&fresh()?, k, j, n0, 0, Some(k as i32))?;
                all_hit += widths.iter().enumerate().any(|(e, &w)| sa[e] != state_at(e, w, t1)) as usize;
            }
        }
    }
    let pass = cases == 35 && acc_ok == cases && r1_ok == cases && r2_ok == cases && omit_hit == cases && all_hit == all_need;
    out.push(exact(
        "astral_dsp_conv_commit",
        "accept + conv_commit: k 1..7, j 0..k, two rounds, widths 5 / 300".into(),
        pass,
        Some(format!("{cases} cases: accept {acc_ok}, round 1 {r1_ok}, round 2 {r2_ok}; controls: anchor left out {omit_hit}/{cases}, all rows {all_hit}/{all_need}")),
    ));
    Ok(())
}

/// K22-I: `InklingOps::ctrl_rms_q8` against `ctrl_apply` followed by `rms_q8`, bit for bit (normalised rows,
/// int8 values and scales): Inkling's hidden size with the strides of the prefill controllers (x rows of a
/// three-query mix, msg rows of four), unit strides without a weight, and a width that leaves threads idle.
fn ctrl_rms_q8_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::inkling::InklingOps;
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let ops = InklingOps::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x22F1);
    for &(dim, nt, xs, ms, weighted) in &[(2304usize, 37usize, 3 * 2304usize, 4 * 2304usize, true), (2304, 5, 2304, 2304, false), (1056, 9, 1056, 2112, true)] {
        let gf = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nt * 2 * dim, 2.0))?;
        let x = DeviceBuffer::from_slice(ctx, &rng.vec_f32((nt - 1) * xs + dim, 1.0))?;
        let msg = DeviceBuffer::from_slice(ctx, &rng.vec_f32((nt - 1) * ms + dim, 1.0))?;
        let w = DeviceBuffer::from_slice(ctx, &rng.vec_f32(dim, 1.5))?;
        let wo = weighted.then_some(&w as &dyn astral_gpu::Dev<f32>);
        let mut c = DeviceBuffer::<f32>::zeroed(ctx, nt * dim)?;
        let (mut y0, mut y1) = (DeviceBuffer::<f32>::zeroed(ctx, nt * dim)?, DeviceBuffer::<f32>::zeroed(ctx, nt * dim)?);
        let (mut q0, mut q1) = (QAct::with_f16(ctx, dim as u32, nt as u32)?, QAct::with_f16(ctx, dim as u32, nt as u32)?);
        ops.ctrl_apply(&stream, &gf, &x, xs, &msg, ms, &mut c, dim as u32, nt as u32)?;
        ops.rms_q8(&stream, &c, dim, wo, Some(&mut y0), &mut q0, nt as u32, 1e-6)?;
        ops.ctrl_rms_q8(&stream, &gf, &x, xs, &msg, ms, wo, Some(&mut y1), &mut q1, nt as u32, 1e-6)?;
        stream.synchronize()?;
        let (a, b) = (y0.to_vec()?, y1.to_vec()?);
        let ((qv0, d0), (qv1, d1)) = (q0.to_host()?, q1.to_host()?);
        let bits = |u: &[f32], v: &[f32]| u.len() == v.len() && u.iter().zip(v).all(|(p, q)| p.to_bits() == q.to_bits());
        let same = bits(&a, &b) && qv0 == qv1 && bits(&d0, &d1);
        out.push(exact("ctrl_rms_q8", format!("dim {dim} tokens {nt} strides {xs} / {ms}{}", if weighted { " weighted" } else { "" }), same, None));
    }
    Ok(())
}

fn rmsnorm_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let stream = Stream::new(ctx)?;
    let rms = RmsNormF32::new(&reg)?;
    let mut rng = Rng::new(0xA57A1);
    // Shapes include Inkling's hidden size (2304), non-multiples of the block, and 1x1.
    let shapes: &[(usize, usize)] = &[(1, 2304), (7, 2304), (64, 2304), (3, 1000), (1, 1), (5, 4097), (2, 128)];
    for &(rows, cols) in shapes {
        for weighted in [false, true] {
            let x = rng.vec_f32(rows * cols, 4.0);
            let w = rng.vec_f32(cols, 1.5);
            let want = reference::rmsnorm_f32(&x, weighted.then_some(w.as_slice()), rows, cols, 1e-6);
            let dx = DeviceBuffer::from_slice(ctx, &x)?;
            let dw = DeviceBuffer::from_slice(ctx, &w)?;
            let mut dy = DeviceBuffer::<f32>::zeroed(ctx, rows * cols)?;
            rms.launch(&stream, &dx, weighted.then_some(&dw as &dyn astral_gpu::Dev<f32>), &mut dy, rows as u32, cols as u32, 1e-6)?;
            stream.synchronize()?;
            let error = compare(&dy.to_vec()?, &want);
            out.push(CaseResult {
                kernel: "astral_rmsnorm_f32",
                case: format!("{rows}x{cols}{}", if weighted { " weighted" } else { " weightless" }),
                error,
                tolerance: RMSNORM_TOL,
                pass: error.max_scaled <= RMSNORM_TOL,
                info: None,
            });
        }
    }
    Ok(())
}

/// Same backend-generic code on CPU (mock) and CUDA: 48 chained norms, like 48 slots.
fn backend_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let cuda = CudaBackend::new(ctx)?;
    let mut rng = Rng::new(0xBACC);
    let (rows, cols) = (16, 2304);
    let x = rng.vec_f32(rows * cols, 3.0);
    let w = rng.vec_f32(cols, 1.2);
    let cpu_y = rmsnorm_chain(&CpuBackend, &x, &w, rows, cols, 48)?;
    let gpu_y = rmsnorm_chain(&cuda, &x, &w, rows, cols, 48)?;
    let error = compare(&gpu_y, &cpu_y);
    out.push(CaseResult { kernel: "backend: cpu vs cuda", case: format!("{rows}x{cols} x48 chain"), error, tolerance: CHAIN_TOL, pass: error.max_scaled <= CHAIN_TOL, info: None });
    Ok(())
}

/// VMM arena: two pools with different block sizes, unique byte patterns, reuse after free.
fn arena_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let mut arena = GpuArena::new(ctx, 256 << 20)?;
    let g = arena.granule();
    let pa = arena.arbiter.register("global_kv", 0)?;
    let pb = arena.arbiter.register("conv_state", 8 << 20)?;
    let mut kv = SlabPool::new(pa, 64 << 10, g);
    let mut st = SlabPool::new(pb, 3 << 20, g); // 3 MiB: not a granule multiple
    let mut blocks = Vec::new();
    for _ in 0..40 {
        blocks.push((0usize, kv.alloc(&mut arena.arbiter).expect("kv block")));
    }
    for _ in 0..4 {
        blocks.push((1usize, st.alloc(&mut arena.arbiter).expect("state block")));
    }
    arena.sync_mapping()?;
    let pattern = |i: usize, n: usize| -> Vec<u8> { (0..n).map(|j| ((i * 131 + j * 7) % 251) as u8).collect() };
    let pools = [&kv, &st];
    for (i, &(p, id)) in blocks.iter().enumerate() {
        let off = pools[p].offset(id).unwrap();
        arena.range().write(off, &pattern(i, pools[p].block_bytes()))?;
    }
    let mut ok = true;
    for (i, &(p, id)) in blocks.iter().enumerate() {
        let off = pools[p].offset(id).unwrap();
        let mut back = vec![0u8; pools[p].block_bytes()];
        arena.range().read(off, &mut back)?;
        ok &= back == pattern(i, back.len());
    }
    // Free every other kv block and reallocate: must reuse addresses, not grow.
    let hw = arena.arbiter.high_water();
    let freed: Vec<_> = blocks.iter().filter(|(p, _)| *p == 0).step_by(2).map(|&(_, id)| id).collect();
    let mut freed_offsets: Vec<usize> = freed.iter().map(|&id| kv.offset(id).unwrap()).collect();
    for id in &freed {
        kv.free(*id)?;
    }
    let mut again: Vec<usize> = (0..freed.len()).map(|_| kv.alloc(&mut arena.arbiter).and_then(|id| kv.offset(id)).unwrap()).collect();
    freed_offsets.sort();
    again.sort();
    ok &= freed_offsets == again && arena.arbiter.high_water() == hw;
    let info = format!("granule {} KiB, mapped {} MiB, kv {} blocks/chunk, state {} B chunk", g >> 10, arena.mapped_bytes() >> 20, kv.blocks_per_chunk(), st.chunk_bytes());
    out.push(exact("mem: VMM arena + slab pools", "write/read/reuse".into(), ok, Some(info)));
    Ok(())
}

/// Q4-17e: the weight arena (`Context::bump_scope`). Carved buffers are 256-byte aligned, in order and disjoint, keep
/// their bytes, and share granules (mapped = carved rounded up to one granule); one scope at a time; after the scope
/// allocations are ordinary again and a new scope can open.
fn bump_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let lens = [1000usize, 3, 300_000, 17, 65_536];
    let scope = ctx.bump_scope(64 << 20)?;
    let mut bufs: Vec<DeviceBuffer<u8>> = lens.iter().map(|&n| DeviceBuffer::zeroed(ctx, n)).collect::<Result<_>>()?;
    let nested_refused = ctx.bump_scope(1 << 20).is_err();
    let (carved, mapped) = scope.finish()?;
    let g = VirtualRange::granularity(ctx)?;
    let pattern = |i: usize, n: usize| -> Vec<u8> { (0..n).map(|j| ((i * 131 + j * 7) % 251) as u8).collect() };
    for (i, b) in bufs.iter_mut().enumerate() {
        b.copy_from_slice(&pattern(i, b.len()))?;
    }
    let mut ok = nested_refused;
    let (first, mut end) = (bufs[0].device_ptr(), 0u64);
    for (i, b) in bufs.iter().enumerate() {
        let p = b.device_ptr();
        ok &= p.is_multiple_of(256) && p >= end && b.to_vec()? == pattern(i, b.len());
        end = p + b.len() as u64;
    }
    let want = lens.iter().fold(0usize, |o, &n| o.div_ceil(256) * 256 + n);
    ok &= carved == want && mapped == want.div_ceil(g) * g;
    let plain = DeviceBuffer::<u8>::zeroed(ctx, 4096)?;
    ok &= !(first..end).contains(&plain.device_ptr());
    ok &= ctx.bump_scope(1 << 20).and_then(|s| s.finish()).is_ok_and(|u| u == (0, 0));
    let info = format!("carved {carved} B, mapped {} KiB, granule {} KiB", mapped >> 10, g >> 10);
    out.push(exact("gpu: bump scope (Q4-17e weight arena)", "align/order/bytes/granules/scope".into(), ok, Some(info)));
    Ok(())
}

/// KV-1: the block pool ([`BlockPool`]) and its ranges. A range takes and returns blocks; short of blocks a map changes nothing;
/// copies (host, device, page-locked) cross block borders; a block that held other bytes reads as zeros when mapped again; the
/// blocks beside an unmapped one keep their bytes; a buffer keeps its range alive, and a dropped range returns its blocks. Times
/// a map and an unmap of 20 blocks.
fn block_pool_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let g = VirtualRange::granularity(ctx)?;
    let pool = BlockPool::new(ctx, 24 * g)?;
    let (a, b) = (pool.range(32 * g)?, pool.range(3 * g)?);
    let mut ok = pool.total() == 24 && pool.available() == 24 && a.mapped() == 0;
    ok &= a.map(0, 3)? && a.map(1, 3)? && a.mapped() == 4 && pool.available() == 20;
    ok &= b.map(0, 3)? && pool.available() == 17;
    ok &= !a.map(0, 32)? && a.mapped() == 4 && pool.available() == 17 && a.map(30, 3).is_err();
    // From the middle of block 0 to the middle of block 3.
    let n = 3 * g / 4;
    let data: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761) | 1).collect();
    let mut x = DeviceBuffer::<u32>::in_range(&a, g / 2, n)?;
    ok &= x.to_vec()?.iter().all(|&v| v == 0);
    x.copy_from_slice(&data)?;
    let stream = Stream::new(ctx)?;
    let mut y = DeviceBuffer::<u32>::in_range(&b, 0, n)?;
    y.copy_range_from_async(0, &x, 0, n, &stream)?;
    let mut pin = PinnedBuffer::<u32>::zeroed(ctx, n)?;
    y.copy_to_pinned_async(&mut pin, 0, &stream)?;
    stream.synchronize()?;
    ok &= x.to_vec()? == data && y.to_vec()? == data && pin.as_slice() == data.as_slice();
    // Block 1 out and back: zeros there, the rest as it was.
    ok &= a.unmap(1, 1)? == 1 && a.unmap(1, 1)? == 0 && a.map(1, 1)?;
    let got = x.to_vec()?;
    let (lo, hi) = (g / 2 / 4, (g + g / 2) / 4);
    ok &= got[..lo] == data[..lo] && got[lo..hi].iter().all(|&v| v == 0) && got[hi..] == data[hi..];
    ok &= DeviceBuffer::<u32>::in_range(&a, 8, 1).is_err() && DeviceBuffer::<u32>::in_range(&a, 31 * g, g / 4 + 1).is_err();
    drop(b);
    ok &= y.to_vec()? == data;
    drop(y);
    let left = pool.available();
    a.unmap(0, 32)?;
    ok &= left == 20 && pool.available() == 24;
    let mut ms = [f64::MAX; 2];
    for _ in 0..5 {
        let t = std::time::Instant::now();
        ok &= a.map(0, 20)?;
        ms[0] = ms[0].min(t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        ok &= a.unmap(0, 20)? == 20;
        ms[1] = ms[1].min(t.elapsed().as_secs_f64() * 1e3);
    }
    let info = format!("granule {} KiB; 20 blocks: map {:.2} ms, unmap {:.2} ms", g >> 10, ms[0], ms[1]);
    out.push(exact("gpu: block pool (KV-1)", "map/short/copies/zeros/drop".into(), ok, Some(info)));
    Ok(())
}

/// M4-A1: `copy_prefix_from_slice` writes only the first `data.len()` elements and leaves the rest; an empty prefix
/// changes nothing; a prefix longer than the buffer is refused and changes nothing.
fn prefix_copy_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let base: Vec<u32> = (0..4099).collect();
    let mut b = DeviceBuffer::from_slice(ctx, &base)?;
    let head: Vec<u32> = (0..1000).map(|i| 1_000_000 + i).collect();
    b.copy_prefix_from_slice(&head)?;
    let mut want = base.clone();
    want[..head.len()].copy_from_slice(&head);
    let mut ok = b.to_vec()? == want;
    b.copy_prefix_from_slice(&[])?;
    ok &= b.to_vec()? == want;
    ok &= b.copy_prefix_from_slice(&vec![7u32; base.len() + 1]).is_err();
    ok &= b.to_vec()? == want;
    out.push(exact("gpu: host-to-device prefix copy (M4-A1)", "prefix/rest/empty/oversize".into(), ok, None));

    // Verify uninitialized uploads (`from_slice` and `from_slice_zero_padded`) overwrite reused
    // non-zero BumpScope memory and zero-pad only the trailing elements.
    let scope = ctx.bump_scope(1 << 20)?;
    let start = scope.carved()?;
    let dirty = DeviceBuffer::from_slice(ctx, &vec![0xA5u8; 8192])?;
    let dirty_ptr = dirty.device_ptr();
    drop(dirty);
    scope.set_carved(start)?;

    let payload: Vec<u8> = (0..4099).map(|i| ((i * 37 + 13) % 251 + 1) as u8).collect();
    let padded = DeviceBuffer::from_slice_zero_padded(ctx, &payload, 16)?;
    let mut want_padded = payload.clone();
    want_padded.resize(payload.len() + 16, 0);
    let mut upload_ok = padded.device_ptr() == dirty_ptr && padded.len() == payload.len() + 16 && padded.to_vec()? == want_padded;
    drop(padded);

    scope.set_carved(start)?;
    let dirty2 = DeviceBuffer::from_slice(ctx, &vec![0x5Au8; 8192])?;
    drop(dirty2);
    scope.set_carved(start)?;
    let exact_buf = DeviceBuffer::from_slice(ctx, &payload)?;
    upload_ok &= exact_buf.device_ptr() == dirty_ptr && exact_buf.to_vec()? == payload;
    drop(exact_buf);

    scope.set_carved(start)?;
    let pad_only = DeviceBuffer::<u8>::from_slice_zero_padded(ctx, &[], 16)?;
    upload_ok &= pad_only.device_ptr() == dirty_ptr && pad_only.to_vec()? == vec![0u8; 16];
    drop(pad_only);

    let no_pad = DeviceBuffer::from_slice_zero_padded(ctx, &payload, 0)?;
    upload_ok &= no_pad.to_vec()? == payload;
    let empty_slice = DeviceBuffer::<u8>::from_slice(ctx, &[])?;
    let empty_padded = DeviceBuffer::<u8>::from_slice_zero_padded(ctx, &[], 0)?;
    upload_ok &= empty_slice.is_empty() && empty_slice.device_ptr() == 0 && empty_slice.to_vec()?.is_empty();
    upload_ok &= empty_padded.is_empty() && empty_padded.device_ptr() == 0 && empty_padded.to_vec()?.is_empty();

    let u32_payload: Vec<u32> = (0..127).map(|i| 0xDEAD_0000 + i).collect();
    let u32_padded = DeviceBuffer::from_slice_zero_padded(ctx, &u32_payload, 4)?;
    let mut want_u32 = u32_payload.clone();
    want_u32.resize(u32_payload.len() + 4, 0);
    upload_ok &= u32_padded.to_vec()? == want_u32;

    upload_ok &= DeviceBuffer::<u8>::from_slice_zero_padded(ctx, &[1u8], usize::MAX).is_err();
    upload_ok &= DeviceBuffer::<u32>::from_slice_zero_padded(ctx, &[], usize::MAX / 2).is_err();
    scope.finish()?;

    out.push(exact("gpu: uninit host-to-device uploads", "from_slice/zero_padded/bump_reuse/edges".into(), upload_ok, None));
    Ok(())
}

/// CUDA graph: capture 48 RMSNorm launches, replay, compare bit-exact with eager, and time both.
fn graph_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let rms = RmsNormF32::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let (rows, cols, steps) = (1u32, 2304u32, 48usize);
    let mut rng = Rng::new(0x6EA9);
    let x = rng.vec_f32((rows * cols) as usize, 2.0);
    let w = rng.vec_f32(cols as usize, 1.0);
    let dx = DeviceBuffer::from_slice(ctx, &x)?;
    let dw = DeviceBuffer::from_slice(ctx, &w)?;
    let mut a = DeviceBuffer::<f32>::zeroed(ctx, x.len())?;
    let mut b = DeviceBuffer::<f32>::zeroed(ctx, x.len())?;

    // One "forward": x -> a, then 47 more alternating a <-> b.
    let enqueue = |s: &Stream, a: &mut DeviceBuffer<f32>, b: &mut DeviceBuffer<f32>| -> Result<()> {
        rms.launch(s, &dx, Some(&dw as &dyn astral_gpu::Dev<f32>), a, rows, cols, 1e-6)?;
        for i in 1..steps {
            if i % 2 == 1 {
                rms.launch(s, a, None, b, rows, cols, 1e-6)?;
            } else {
                rms.launch(s, b, Some(&dw as &dyn astral_gpu::Dev<f32>), a, rows, cols, 1e-6)?;
            }
        }
        Ok(())
    };

    enqueue(&stream, &mut a, &mut b)?;
    stream.synchronize()?;
    let eager = b.to_vec()?;

    let graph = stream.capture(|s| enqueue(s, &mut a, &mut b))?;
    let zeros = vec![0f32; x.len()];
    a.copy_from_slice(&zeros)?;
    b.copy_from_slice(&zeros)?;
    graph.launch(&stream)?;
    stream.synchronize()?;
    let replay = b.to_vec()?;
    let same = eager.iter().zip(&replay).all(|(p, q)| p.to_bits() == q.to_bits());

    // Timing: host time to enqueue + GPU time per forward, eager vs graph.
    let iters = 200;
    let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
    let t = Instant::now();
    e0.record(&stream)?;
    for _ in 0..iters {
        enqueue(&stream, &mut a, &mut b)?;
    }
    e1.record(&stream)?;
    let eager_host_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    e1.synchronize()?;
    let eager_gpu_us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
    let t = Instant::now();
    e0.record(&stream)?;
    for _ in 0..iters {
        graph.launch(&stream)?;
    }
    e1.record(&stream)?;
    let graph_host_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    e1.synchronize()?;
    let graph_gpu_us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
    let info = format!("{steps} launches/forward: eager {eager_gpu_us:.1} us GPU ({eager_host_us:.1} us host enqueue), graph {graph_gpu_us:.1} us GPU ({graph_host_us:.1} us host)");
    out.push(exact("gpu: CUDA graph replay", format!("{steps}-launch forward == eager"), same, Some(info)));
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

/// MXFP4 GEMV vs the f64 reference, then effective weight bandwidth on a matrix larger than L2.
fn mxfp4_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

fn err_vs_l1(got: &[f32], want: &[f32], l1: &[f64]) -> ErrorStats {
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
fn mxfp4_mma_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// Random GGUF-format bytes for `n_mats` matrices of `n x k` elements of type `ty`, with scales
/// chosen so values stay well scaled.
fn random_ggml(rng: &mut Rng, ty: GemvType, n_mats: usize, n: usize, k: usize) -> Vec<u8> {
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
                    }
                    b
                })
                .collect()
        }
    }
}

/// Q4-17Q H2b step 2: `astral_gemm_<iq>_mma` (P1 work items, f16 activations) vs the CPU decoders with f16-rounded
/// activations, for the six IQ types at both expert shapes, with clamped ids and per-expert scales.
fn q4_iq_mma_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::ops::QAct;
    let reg = KernelRegistry::load(ctx)?;
    let g = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A4);
    let mats = 8usize;
    let mut ids: Vec<i32> = (0..72 * 4).map(|_| (rng.next_u64() % mats as u64) as i32).collect();
    ids[5] = -1;
    ids[77] = 999;
    let slots = ids.len();
    let types = [GemvType::Iq1M, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq3Xxs, GemvType::Iq3S];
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
fn q4_iq_s8_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// Q4-21 ASTRAL_Q4_IQ_LB: IQ2_XS, IQ2_S and IQ1_M on the raw-block int8 kernels (a scale per 16, two k16 mma per 32-group) vs the
/// CPU decoders on the int8 activations they read, on 4 and 8 warps, at both expert shapes (items of 128, clamped ids, per-expert
/// scales), and a split-K grid (few items).
fn q4_iq_lb_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
    for ty in [GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq1M] {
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
                    case: format!("{ty:?} n{n} k{k} {slots} slots, items of {tok}: per-16 scales vs int8-activation reference"),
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
fn iq_ggml(t: GemvType) -> astral_quant::GgmlType {
    use astral_quant::GgmlType as G;
    match t {
        GemvType::Iq1M => G::Iq1M,
        GemvType::Iq2Xxs => G::Iq2Xxs,
        GemvType::Iq2Xs => G::Iq2Xs,
        GemvType::Iq2S => G::Iq2S,
        GemvType::Iq3Xxs => G::Iq3Xxs,
        GemvType::Iq3S => G::Iq3S,
        t => panic!("{t:?} is not an IQ type"),
    }
}

/// Q4-17Q H2a: the IQ expert GEMV (`astral_gemv_iq*`) vs `astral_quant::iq` (bit-exact to llama.cpp) for the six
/// types of the ISTA GSQ-RCO GGUF, at the Qwen4 expert shapes (gate_up 1024 x 2048, down 2048 x 512), through the id
/// path with per-expert scales; the grouped (2..=64 slots) and sorted (prefill) kernels must give the same bits, and a
/// slot's output must not depend on how many slots share the launch.
fn q4_iq_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let gemv = Gemv::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A3);
    let types = [GemvType::Iq1M, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq3Xxs, GemvType::Iq3S];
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
fn q4_iq_group_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
    // L4 (v3.0.441, A class): astral_gemv_iq3_xxs_dq3{a,b,c} likewise.
    gd3.set_iq_dq3x(true);
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x1A4);
    let mats = 16usize;
    let types = [GemvType::Iq1M, GemvType::Iq2Xxs, GemvType::Iq2Xs, GemvType::Iq2S, GemvType::Iq3Xxs, GemvType::Iq3S];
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
                }
            }
        }
    }
    Ok(())
}

/// Q4-10a: a launch-invariant [`Gemv`] gives each of 128 tokens the same output bits in one launch of 128 as in
/// 128 launches of one, on a BF16 matrix short enough (the Qwen4 GDN a / b projection) for the block-per-row
/// kernel at one token. The default Gemv runs the same work for the info line: its differing outputs show that
/// the comparison can see the kernel switch.
fn gemv_launch_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// Q4-21 ASTRAL_Q4_GEMV_ST: `astral_gemv_bf16_st` (rows staged whole in shared memory) bit for bit the warp-per-row BF16 GEMV
/// (launch-invariant, as decode runs it), odd and even row counts, one and three slots; GPU time of 100 warm launches each.
fn gemv_st_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x57A6);
    for &(n, k, slots) in &[(260usize, 8192usize, 1usize), (257, 8192, 1), (2048, 2048, 1), (64, 2048, 3), (8, 2048, 1)] {
        let raw = random_ggml(&mut rng, GemvType::Bf16, 1, n, k);
        let m = GemvMatrix::upload(ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], None)?;
        let dx = DeviceBuffer::from_slice(ctx, &rng.vec_f32(slots * k, 1.0))?;
        let zeros = DeviceBuffer::from_slice(ctx, &vec![0i32; slots])?;
        let run = |st: bool| -> Result<(Vec<f32>, f64)> {
            let mut g = Gemv::new(&reg)?;
            g.set_launch_invariant(true);
            g.set_bf16_st(st);
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, slots * n)?;
            g.launch_ids(&stream, &m, &dx, k as u32, &mut y, &zeros)?;
            let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
            e0.record(&stream)?;
            for _ in 0..100 {
                g.launch_ids(&stream, &m, &dx, k as u32, &mut y, &zeros)?;
            }
            e1.record(&stream)?;
            stream.synchronize()?;
            Ok((y.to_vec()?, f64::from(e0.elapsed_ms(&e1)?) * 10.0))
        };
        let ((a, ta), (b, tb)) = (run(false)?, run(true)?);
        let same = a.iter().zip(&b).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
        let nz = b.iter().filter(|v| **v != 0.0).count();
        out.push(exact(
            "astral_gemv_bf16_st",
            format!("BF16 n{n} k{k} x{slots}: rows staged in shared memory, bit for bit the warp-per-row kernel"),
            same == a.len() && nz > a.len() / 2,
            Some(format!("{same} of {} equal; {tb:.2} us vs {ta:.2} us", a.len())),
        ));
    }
    Ok(())
}

/// PW-04: the shared-matrix BF16 kernel (2 / 4 / 8 slots per warp) against the launch-invariant warp-per-row
/// kernel, bit for bit: row counts that are and are not multiples of 8, slot counts that leave a partial last
/// group, with and without a matrix scale. Every case must also leave most outputs nonzero.
fn gemv_shared_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
fn items1_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
fn split_k_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
fn gemv_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
    Ok(())
}
