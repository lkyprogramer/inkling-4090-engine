// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Qwen4 sparse attention, its index and the draft's attention.

use super::*;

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
pub(super) fn q4_sparse_group_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
pub(super) fn q4_kv8_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// L1 (v3.0.422): `astral_q4d_attn_part` + `_merge` against `astral_q4d_attn` bit for bit: the draft's shape (block 8,
/// 16 heads over 2 KV heads, window 2048, a ring of 4096 rows) at the first position, inside the first window, at its end,
/// where the window wraps the ring, and one row; 8 heads over 2 KV heads with a small window and ring. Then
/// `astral_q4d_remap` against the host map (ids outside the map unchanged).
pub(super) fn q4_draft_attn2_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

    // GPU parity for astral_q4d_q8_to_q6 against CPU q8_rows_max31 + pack_q6_rows across zero blocks,
    // max-magnitude blocks (-128/+127 and .5 ties), subnormal/zero/negative f16 scales, and random Q8_0 rows.
    let q8_rows_max31 = |qs: &[u8], sc: &[u8]| -> (Vec<u8>, Vec<u8>) {
        let (mut q, mut s) = (Vec::with_capacity(qs.len()), Vec::with_capacity(sc.len()));
        for (b, d) in qs.as_chunks::<32>().0.iter().zip(sc.as_chunks::<2>().0) {
            let amax = b.iter().map(|v| (*v as i8).unsigned_abs()).max().unwrap_or(0);
            let x = 31.0 / f32::from(amax.max(1));
            q.extend(b.iter().map(|v| (f32::from(*v as i8) * x).round() as i8 as u8));
            s.extend_from_slice(&astral_quant::f32_to_f16(astral_quant::f16_to_f32(u16::from_le_bytes(*d)) / x).to_le_bytes());
        }
        (q, s)
    };
    for (n, k) in [(3usize, 32usize), (17, 256)] {
        let nblk = n * (k / 32);
        let mut qs = vec![0u8; n * k];
        let mut sc = vec![0u8; nblk * 2];
        for b in 0..nblk {
            let blk = &mut qs[b * 32..(b + 1) * 32];
            let scale_bits: u16 = match b {
                // Zero block with zero scale
                0 => 0x0000,
                // Max-magnitude block with -128, +127, and subnormal scale
                1 => {
                    for (j, slot) in blk.iter_mut().enumerate() {
                        *slot = match j {
                            0 => (-128i8) as u8,
                            1 => 127i8 as u8,
                            2 => (-127i8) as u8,
                            _ => (((j as i32 * 37) % 255) - 127) as i8 as u8,
                        };
                    }
                    0x0001
                }
                // Halfway (.5) tie block (amax = 62 -> x = 0.5) with negative f16 scale
                2 => {
                    for (j, slot) in blk.iter_mut().enumerate() {
                        *slot = match j {
                            0 => 62i8 as u8,
                            1 => (-62i8) as u8,
                            2 => 1i8 as u8,
                            3 => (-1i8) as u8,
                            4 => 3i8 as u8,
                            5 => (-3i8) as u8,
                            _ => ((j as i8).wrapping_mul(5).wrapping_sub(61)) as u8,
                        };
                    }
                    astral_quant::f32_to_f16(-0.0123)
                }
                // Zero block with largest subnormal scale and -0.0
                3 => 0x03ff,
                4 => 0x8000,
                // Random Q8_0 blocks
                _ => {
                    for (j, slot) in blk.iter_mut().enumerate() {
                        *slot = (rng.next_u64() & 0xff) as u8;
                        if b == 5 && j == 0 {
                            *slot = (-128i8) as u8;
                        }
                    }
                    astral_quant::f32_to_f16(rng.unit_f32() * 0.05)
                }
            };
            sc[b * 2..b * 2 + 2].copy_from_slice(&scale_bits.to_le_bytes());
        }
        let (q_ref, s_ref) = q8_rows_max31(&qs, &sc);
        let packed_ref = astral_quant::pack_q6_rows(&q_ref, n, k)?;
        let (d_qs, d_sc) = (DeviceBuffer::from_slice(ctx, &qs)?, DeviceBuffer::from_slice(ctx, &sc)?);
        let mut out_qs = DeviceBuffer::<u8>::zeroed(ctx, n * (3 * k / 4))?;
        let mut out_aux = DeviceBuffer::<u8>::zeroed(ctx, nblk * 2)?;
        q4.draft_q8_to_q6(&stream, &d_qs, &d_sc, &mut out_qs, &mut out_aux, n as u32, k as u32)?;
        stream.synchronize()?;
        let (got_qs, got_aux) = (out_qs.to_vec()?, out_aux.to_vec()?);
        let m = astral_kernels::ops::GemvMatrix::from_device_q6(n as u32, k as u32, out_qs, out_aux)?;
        let pass = got_qs == packed_ref && got_aux == s_ref && m.q6 && m.n == n as u32 && m.k == k as u32;
        out.push(exact("astral_q4d_q8_to_q6", format!("{n} x {k}: zero, -128/+127, .5-tie, subnormal/neg scales, and random Q8_0 rows byte-exact"), pass, None));
    }
    Ok(())
}

/// Q4-21: `astral_q4_idx_topk2` and `astral_q4_idx_topk3` against `astral_q4_idx_topk` through `Qwen4Ops::idx_select`, equal
/// kept blocks and counts: random keys (few ties), block keys drawn from 3 rows (heavy ties: the equal-key ranks decide; at
/// 51,200 blocks more keys of the selected top byte than topk3 holds in shared memory), queries under K, a long context
/// (51,200 blocks, K 512), several score groups (t0 > 0) and rows that are not 16-byte aligned (nbmax 517).
pub(super) fn q4_topk2_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
            q4.set_topk5(v == 5);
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
        for (v, name) in [(2u8, "astral_q4_idx_topk2"), (3, "astral_q4_idx_topk3"), (4, "astral_q4_idx_topk_seg"), (5, "astral_q4_idx_topk5")] {
            let b = run(v)?;
            let full = b.1.iter().filter(|n| **n == k as i32).count();
            let case = format!("K {k} nbmax {nbmax} tokens {t} at {pos}, score rows {srows}, {distinct} distinct keys: vs astral_q4_idx_topk, equal");
            out.push(exact(name, case, a == b && b.1.iter().all(|n| *n > 0), Some(format!("{full} of {t} queries kept K"))));
        }
    }
    q4.set_topk2(false);
    q4.set_topk3(false);
    q4.set_topk_seg(false);
    q4.set_topk5(false);
    // L4: topk5 against topk3 on the deployed tensor-core scores of 128 queries (one IDX_G group) late in a 204,800 context, and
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
        for t5 in [false, true] {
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
        let same5 = res[1].0 == res[0].0 && res[1].1 == res[0].1 && res[0].1.iter().all(|n| *n == k as i32);
        let case = format!("K {k} nbmax {nbmax}, {t} queries at {pos} (tensor-core scores): vs astral_q4_idx_topk3, equal");
        out.push(exact("astral_q4_idx_topk5", case, same5, Some(format!("idx_select {:.1} us vs {:.1} us (topk3)", res[1].2, res[0].2))));
    }
    q4.set_topk5(false);
    q4.set_topk3(false);
    q4.set_idx_g(false);
    q4.set_idx_mma(false);
    Ok(())
}

/// Q4-21: `Qwen4Ops::idx_select` with `set_idx_g` against without, equal kept blocks and counts (the score rows rounded down to
/// a multiple of 128: 300 queries in groups of 128 instead of 200; 162 rows of 51,200 blocks as at 204,800; under 128 rows:
/// unchanged), through the tensor-core scores and topk2 as deployed.
pub(super) fn q4_idx_g_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// M4-B: `Qwen4Ops::idx_select` through `astral_q4_idx_score_rt` against `astral_q4_idx_score`, bit for bit (the score
/// buffer after the last group, every query's kept blocks and count): Qwen4's indexer shape (4 heads of 128, c 4) at a
/// launch of one partial row tile, several tiles with a partial one, a score buffer of fewer rows than the launch
/// (several groups, t0 > 0), queries that see more blocks than K, all of them under K, more blocks than nbmax (the
/// clamp), block counts that are not multiples of 64 or 8, one query (decode), 2 and 1 index heads (2 and 4 rows per
/// pass, a partial pass), and 2 heads of 64 (not taken: both runs use astral_q4_idx_score).
pub(super) fn q4_idx_rows_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let mut q4 = astral_kernels::qwen4::Qwen4Ops::new(&reg)?;
    q4.set_qsa_keep_all(false); // This group compares even the scores the selector does not need.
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

/// f16 values two to an f32, as `ASTRAL_Q4_IDX_K16=1` keeps the block keys.
fn halves(v: &[f32]) -> Vec<f32> {
    v.as_chunks::<2>().0.iter().map(|p| f32::from_bits(u32::from(astral_quant::f32_to_f16(p[0])) | u32::from(astral_quant::f32_to_f16(p[1])) << 16)).collect()
}

/// `ASTRAL_Q4_IDX_K16`: the block keys `idx_prep` keeps are the f32 ones rounded, and the scores and kept blocks of `idx_select` over them
/// those of the f32 kernels, bit for bit: over the f32 keys on tensor cores (which round them), over the rounded keys elsewhere.
pub(super) fn q4_idx_k16_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    use astral_kernels::qwen4_rows::{rows_table, IdxShape, Qwen4Rows, Seg, StateOff, IDX_SOLO, ROWS_MAX};
    let reg = KernelRegistry::load(ctx)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x16);
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let x = IdxShape { heads: 4, dim: 128, compress: 4, rotary: 64, theta: 1e4, eps: 1e-6, capacity: 4096 };
    let (w, cap) = (5 * 128, x.capacity as usize);
    for (rows, pos) in [(1u32, 7u32), (8, 1022), (5, 3), (37, 6), (300, 1501)] {
        let n = rows as usize;
        let qk = DeviceBuffer::from_slice(ctx, &rng.vec_f32(n * w, 1.0))?;
        let (qn, kn) = (DeviceBuffer::from_slice(ctx, &rng.vec_f32(128, 1.0))?, DeviceBuffer::from_slice(ctx, &rng.vec_f32(128, 1.0))?);
        let ring = rng.vec_f32(cap * 128, 1.0);
        let posb = DeviceBuffer::from_slice(ctx, &[pos as i32])?;
        for table in [false, true] {
            if table && n > ROWS_MAX {
                continue;
            }
            let run = |k16: bool| -> Result<Vec<f32>> {
                let mut qi = DeviceBuffer::<f32>::zeroed(ctx, n * 512)?;
                // One buffer, as in a state: the ring, then the block keys.
                let len = if k16 { cap / 4 * 64 } else { cap / 4 * 128 };
                let mut state = DeviceBuffer::from_slice(ctx, &[ring.as_slice(), &vec![0.0; len]].concat())?;
                if table {
                    let mut ops = Qwen4Rows::new(&reg)?;
                    ops.set_idx_k16(k16);
                    let base = state.device_ptr();
                    let tab = DeviceBuffer::from_slice(ctx, &rows_table(&[Seg { base, pos, n: rows, ..Seg::default() }])?)?;
                    let (raw, keys) = (StateOff::of(&state.view(0, cap * 128)?, base)?, StateOff::of(&state.view(cap * 128, len)?, base)?);
                    ops.idx_prep(&stream, &qk, w, 0, &qn, &kn, &mut qi, raw, keys, &tab, x, rows, 1)?;
                } else {
                    let mut ops = Qwen4Ops::new(&reg)?;
                    ops.set_idx_k16(k16);
                    let mut raw = DeviceBuffer::from_slice(ctx, &ring)?;
                    let mut keys = state.view_mut(cap * 128, len)?;
                    ops.idx_prep(&stream, &qk, w, 0, &qn, &kn, &mut qi, &mut raw, &mut keys, &posb, x.heads, x.dim, x.compress, x.rotary, x.theta, x.eps, x.capacity, rows)?;
                }
                stream.synchronize()?;
                state.to_vec_range(cap * 128, len)
            };
            let (full, half) = (run(false)?, run(true)?);
            let wrote = full.iter().filter(|v| **v != 0.0).count();
            let blocks = ((pos + rows) / 4 - pos / 4) as usize;
            let same = bits(halves(&full)) == bits(half);
            out.push(exact(
                "astral_q4_idx_blocks_h",
                format!("rows {rows} at {pos}, table {table}: vs the f32 keys rounded"),
                same && wrote > blocks * 100,
                Some(format!("{blocks} blocks, {wrote} values")),
            ));
        }
    }
    let (k, nb) = (512u32, 9217u32);
    let x = IdxShape { capacity: nb * 4, ..x };
    let keys = rng.vec_f32(nb as usize * 128, 1.0);
    let round: Vec<f32> = keys.iter().map(|v| astral_quant::f16_to_f32(astral_quant::f32_to_f16(*v))).collect();
    let (full, round, half) = (DeviceBuffer::from_slice(ctx, &keys)?, DeviceBuffer::from_slice(ctx, &round)?, DeviceBuffer::from_slice(ctx, &halves(&keys))?);
    for (mode, rows, srows, heads, pos) in [
        ("scalar", 5u32, 5u32, 4u32, 30001u32),
        ("rt", 8, 8, 4, 36000),
        ("rt", 37, 13, 1, 2040),
        ("mma", 73, 73, 4, 36000),
        ("mma", 137, 67, 4, 2000),
        ("rt_l", 8, 8, 2, 36000),
        ("sp_l", 8, 8, 4, 36000),
        ("sp_l", 5, 5, 4, 9000),
    ] {
        for keep in [false, true] {
            let x = IdxShape { heads, ..x };
            let qi = DeviceBuffer::from_slice(ctx, &rng.vec_f32((rows * heads * 128) as usize, 1.0))?;
            let posb = DeviceBuffer::from_slice(ctx, &[pos as i32])?;
            let run = |k16: bool| -> Result<(Vec<u32>, Vec<i32>, Vec<i32>)> {
                let buf = match (k16, mode) {
                    (true, _) => &half,
                    (false, "mma") => &full,
                    (false, _) => &round,
                };
                let mut sc = DeviceBuffer::from_slice(ctx, &vec![-7.0f32; (srows * nb) as usize])?;
                let mut kept = DeviceBuffer::from_slice(ctx, &vec![-1i32; Qwen4Rows::kept_rows(x, k, rows) * k as usize])?;
                let mut nk = DeviceBuffer::from_slice(ctx, &vec![-1i32; rows as usize])?;
                if matches!(mode, "rt_l" | "sp_l") {
                    let mut ops = Qwen4Rows::new(&reg)?;
                    ops.set_idx_k16(k16);
                    ops.set_qsa_keep_all(keep);
                    ops.set_idx_fuse(if mode == "sp_l" { Some((DeviceBuffer::zeroed(ctx, ROWS_MAX)?, IDX_SOLO)) } else { None })?;
                    let tab = DeviceBuffer::from_slice(ctx, &rows_table(&[Seg { base: buf.device_ptr(), pos, n: rows, ..Seg::default() }])?)?;
                    ops.idx_select(&stream, &qi, StateOff::of(buf, buf.device_ptr())?, &mut sc, &mut kept, &mut nk, &tab, x, k, rows, 1)?;
                } else {
                    let mut ops = Qwen4Ops::new(&reg)?;
                    ops.set_idx_k16(k16);
                    ops.set_qsa_keep_all(keep);
                    ops.set_idx_rows(mode != "scalar");
                    ops.set_idx_mma(mode == "mma");
                    ops.idx_select(&stream, &qi, buf, &mut sc, &mut kept, &mut nk, &posb, heads, 128, 4, k, nb, rows)?;
                }
                stream.synchronize()?;
                Ok((bits(sc.to_vec()?), kept.to_vec_range(0, (rows * k) as usize)?, nk.to_vec()?))
            };
            let (a, b) = (run(false)?, run(true)?);
            let scored = b.0.iter().filter(|v| **v != (-7.0f32).to_bits()).count();
            let case = format!("{mode} rows {rows} scores {srows} heads {heads} at {pos}, keep_all {keep}: vs the f32 kernel, bit for bit");
            out.push(exact("astral_q4_idx_score_h", case, a == b && scored > 0, Some(format!("{scored} scores written"))));
        }
    }
    Ok(())
}

/// Replay each graph at short, crossing and long positions, then return to a short history. Require the same kept
/// blocks and counts, untouched short rows of score scratch, and bitwise equal scores wherever selection is needed.
pub(super) fn q4_qsa_keep_all_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::Qwen4Ops;
    use astral_kernels::qwen4_rows::{rows_table, IdxShape, Qwen4Rows, Seg, StateOff, IDX_SOLO, ROWS_MAX, TABLE_WORDS};
    let reg = KernelRegistry::load(ctx)?;
    let stream = Stream::new(ctx)?;
    let mut rng = Rng::new(0x4A11);
    let (k, c, nb) = (512u32, 4u32, 9217u32);
    let keys = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nb as usize * 128, 1.0))?;
    let other = DeviceBuffer::from_slice(ctx, &rng.vec_f32(nb as usize * 128, 1.0))?;
    let off = StateOff::of(&keys, keys.device_ptr())?;
    // (kernel, query rows, score rows, heads). Non-aligned suffixes in a partial tile and in later groups.
    for (mode, rows, srows, heads) in [("scalar", 8, 8, 4), ("rt", 8, 8, 4), ("rt", 37, 13, 1), ("mma", 73, 73, 4), ("mma", 137, 67, 4), ("rt_l", 8, 8, 2), ("sp_l", 8, 8, 4)] {
        let x = IdxShape { heads, dim: 128, compress: c, rotary: 64, theta: 1e4, eps: 1e-6, capacity: nb * c };
        let batched = matches!(mode, "rt_l" | "sp_l");
        let mut q4 = Qwen4Ops::new(&reg)?;
        q4.set_idx_rows(mode != "scalar");
        q4.set_idx_mma(mode == "mma");
        q4.set_topk3(true);
        q4.set_topk5(true);
        q4.set_topk_seg(true);
        let mut batch = Qwen4Rows::new(&reg)?;
        if mode == "sp_l" {
            batch.set_idx_fuse(Some((DeviceBuffer::zeroed(ctx, ROWS_MAX)?, IDX_SOLO)))?;
        }
        let qi = DeviceBuffer::from_slice(ctx, &rng.vec_f32((rows * heads * 128) as usize, 1.0))?;
        let mut pos = DeviceBuffer::<i32>::zeroed(ctx, 1)?;
        let mut tab = DeviceBuffer::<u64>::zeroed(ctx, TABLE_WORDS)?;
        let blank = vec![-7.0f32; (srows * nb) as usize];
        let empty = vec![-1i32; Qwen4Rows::kept_rows(x, k, rows) * k as usize];
        let counts = vec![-1i32; rows as usize];
        let mut sc = DeviceBuffer::from_slice(ctx, &blank)?;
        let mut kept = DeviceBuffer::from_slice(ctx, &empty)?;
        let mut nk = DeviceBuffer::from_slice(ctx, &counts)?;
        let mut capture = |on| {
            q4.set_qsa_keep_all(on);
            batch.set_qsa_keep_all(on);
            stream.capture(|s| {
                if batched {
                    batch.idx_select(s, &qi, off, &mut sc, &mut kept, &mut nk, &tab, x, k, rows, 2)
                } else {
                    q4.idx_select(s, &qi, &keys, &mut sc, &mut kept, &mut nk, &pos, heads, 128, c, k, nb, rows)
                }
            })
        };
        let (full, skip) = (capture(false)?, capture(true)?);
        for (p, other_p) in [(0, 0), (2048, 36000), (1982, 2049), (2051, 0), (36000, 2050), (2043, 3)] {
            let positions: Vec<u32> = if batched {
                let segs = [Seg { base: keys.device_ptr(), pos: p, n: 4, ..Seg::default() }, Seg { base: other.device_ptr(), pos: other_p, n: 4, ..Seg::default() }];
                tab.copy_from_slice(&rows_table(&segs)?)?;
                segs.iter().flat_map(|s| s.pos..s.pos + s.n).collect()
            } else {
                pos.copy_from_slice(&[p as i32])?;
                (p..p + rows).collect()
            };
            let mut run = |graph: &astral_gpu::GraphExec| -> Result<(Vec<f32>, Vec<i32>, Vec<i32>)> {
                sc.copy_from_slice(&blank)?;
                kept.copy_from_slice(&empty)?;
                nk.copy_from_slice(&counts)?;
                graph.launch(&stream)?;
                stream.synchronize()?;
                Ok((sc.to_vec()?, kept.to_vec_range(0, (rows * k) as usize)?, nk.to_vec()?))
            };
            let (a, b) = (run(&full)?, run(&skip)?);
            let kept_ok = a.1 == b.1
                && a.2 == b.2
                && positions.iter().enumerate().all(|(r, p)| {
                    let n = (p + 1) / c;
                    b.2[r] == n.min(k) as i32 && (n > k || b.1[r * k as usize..][..n as usize].iter().copied().eq(0..n as i32))
                });
            let scores_ok = (0..srows).all(|r| {
                // Groups reuse scratch from row zero. Counts grow monotonically within a single conversation.
                let last = r + (rows - 1 - r) / srows * srows;
                let n = (positions[last as usize] + 1) / c;
                let range = (r * nb) as usize..((r + 1) * nb) as usize;
                let (old, new) = (&a.0[range.clone()], &b.0[range]);
                old[..n as usize].iter().all(|v| *v >= 0.0) && if n <= k { new.iter().all(|v| *v == -7.0) } else { old.iter().zip(new).all(|(u, v)| u.to_bits() == v.to_bits()) }
            });
            let case = format!("{mode} rows {rows} scores {srows} heads {heads} at {p}/{other_p}: graph replay");
            out.push(exact("q4_qsa_keep_all", case, kept_ok && scores_ok, Some(format!("kept={kept_ok} scores={scores_ok}"))));
        }
    }
    Ok(())
}
