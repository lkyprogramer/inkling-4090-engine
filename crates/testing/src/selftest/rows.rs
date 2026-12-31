// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The rows kernels of rounds of several conversations.

use super::*;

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
pub(super) fn q4_rows_idx_fuse_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// `ASTRAL_Q4_ATTN_FUSE` and `ATTN_SHARE`: the sparse attention, its merge and its gate in one launch against three, bit for bit: K 512, rows of a few
/// positions (every block kept, a tail alone), of a full selection with and without a tail, one row and eight.
pub(super) fn q4_rows_attn_fuse_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::qwen4::{sparse_max_splits, sparse_workspace, Qwen4Ops, Q4_HD};
    use astral_kernels::qwen4_rows::{rows_table, AttnShape, Kv8, Qwen4Rows, Seg, StateOff, ROWS_MAX, SHARE_ROWS};
    let reg = KernelRegistry::load(ctx)?;
    let (mut ops, q4) = (Qwen4Rows::new(&reg)?, Qwen4Ops::new(&reg)?);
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
    for (pos, rows) in [(0u32, 3u32), (90, 8), (2046, 8), (3500, 1), (3800, 3), (4000, 4), (4080, 8)] {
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
        for (fuse, share) in [(None, false), (Some((&gate, &cnt)), false), (Some((&gate, &cnt)), true)] {
            ops.set_attn_share(share);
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
        let full = res[0].0.iter().filter(|v| **v != 0.0 && v.is_finite()).count() == rows as usize * 16 * hd;
        for (r, name) in res[1..].iter().zip(["astral_q4_attn_sparse8_fused_l", "astral_q4_attn_sparse8_share_l"]) {
            if name.ends_with("share_l") && rows < SHARE_ROWS {
                continue; // the launch per head again
            }
            let same = full && res[0].0.iter().zip(&r.0).all(|(x, y)| x.to_bits() == y.to_bits());
            out.push(exact(name, format!("{rows} rows at {pos}, K {k}: vs three launches, equal"), same, Some(format!("{:.2} us vs {:.2} us", r.1, res[0].1))));
        }
    }
    Ok(())
}

/// `ASTRAL_Q4_DRAFT_ATTN_TC=1`: the draft's attention on tensor cores against the f32 one: the same values but for the f16 rounding, at the
/// first position, inside the first window, over the ring's end, and for rows of two conversations.
pub(super) fn q4_rows_draft_tc_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
pub(super) fn q4_rows_draft_fuse_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    use astral_kernels::dspark::{DevIndex, DsparkOps, HeadDst, KvRef};
    use astral_kernels::qwen4_rows::{draft_table, DraftRow, DraftRows, DraftShape, StateOff};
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
            let rows = if is_feed { &feed } else { &block };
            let pos_buf = DeviceBuffer::from_slice(ctx, &rows.iter().map(|r| r.pos as i32).collect::<Vec<_>>())?;
            let base = st[0].device_ptr();
            let (kc, vc) = (StateOff::of(&st[0].view(0, n)?, base)?, StateOff::of(&st[0].view(n, n)?, base)?);
            let (mut got, mut us) = (Vec::new(), 0.0f64);
            for fuse in [false, true] {
                for s in &mut st {
                    s.zero_async(&stream)?;
                }
                let mut s = DeviceBuffer::from_slice(ctx, &src)?;
                if fuse {
                    let once = || ops.head_prep3(&stream, s.device_ptr(), stride, (kc, vc), (&qn, &kn), &tab, is_feed, 8, a, theta, eps);
                    once()?;
                    stream.synchronize()?;
                    got.push((bits(&s)?, bits(&st[0])?, bits(&st[1])?));
                    us = us_each(&stream, once)?;
                } else {
                    let sptr = s.device_ptr();
                    for (r, dr) in rows.iter().enumerate() {
                        if dr.base == 0 {
                            continue;
                        }
                        let rptr = sptr + (r * stride as usize * 4) as u64;
                        let p = DevIndex::of(&pos_buf, r as u32)?;
                        if heads > 0 {
                            let mut rv = s.view_mut(r * stride as usize, stride as usize)?;
                            dsp.head_prep(&stream, rptr, stride, HeadDst::Rows { buf: &mut rv, stride }, Some(&qn), true, p, 1, heads, theta, eps)?;
                        }
                        let kv = |off_bytes: u64| KvRef { ptr: dr.base + off_bytes, bytes: n * 4, rows: a.ring, stride: kvw as u32, ring: true, half: false };
                        dsp.head_prep(&stream, rptr + kq, stride, HeadDst::Cache(kv(0)), Some(&kn), true, p, 1, a.kv_heads, theta, eps)?;
                        dsp.head_prep(&stream, rptr + kq + 4 * kvw as u64, stride, HeadDst::Cache(kv((n * 4) as u64)), None, false, p, 1, a.kv_heads, theta, eps)?;
                    }
                    stream.synchronize()?;
                    got.push((bits(&s)?, bits(&st[0])?, bits(&st[1])?));
                }
            }
            let some = got[0].1.iter().filter(|v| **v != 0).count() > 1000;
            out.push(exact("astral_dsp_head_prep3_l", format!("{case}, {part} rows: the bits of DsparkOps::head_prep"), got[0] == got[1] && some, Some(format!("{us:.2} us"))));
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
pub(super) fn q4_rows_gdn_fuse_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
    let mut tmp_state = DeviceBuffer::<f32>::zeroed(ctx, 3 * w)?;
    for c in cases {
        let rows: u32 = c.iter().map(|s| s.0).sum();
        let mut res = Vec::new();
        let mut us = 0.0f64;
        for fuse in [false, true] {
            let mut st = states.iter().map(|s| DeviceBuffer::from_slice(ctx, s)).collect::<Result<Vec<_>>>()?;
            let segs: Vec<Seg> = c.iter().zip(&st).map(|(&(n, k0, k), b)| Seg { base: b.device_ptr(), pos: 100, n, k0, k }).collect();
            let tab = DeviceBuffer::from_slice(ctx, &rows_table(&segs)?)?;
            let base = st[0].device_ptr();
            let (tail, ssm) = (StateOff::of(&st[0].view(0, 3 * w)?, base)?, StateOff::of(&st[0].view(3 * w, vh * 128 * 128)?, base)?);
            let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, ROWS_MAX * n);
            let (mut qkv, mut beta, mut g, mut core) = (z(w)?, z(vh)?, z(vh)?, z(vh * 128)?);
            let old = GdnRows { qkv: &old_qkv, beta: &old_beta, g: &old_g };
            if fuse {
                let x = GdnPrep { conv: &conv, ab: &ab, neg_a: &neg_a, dt_bias: &dt_bias };
                ops.gdn_conv_prep(&stream, sh, &src, &prev, row, &x, (&mut qkv, &mut beta, &mut g), &tab, tail, rows)?;
                ops.gdn_recur(&stream, &GdnRows { qkv: &qkv, beta: &beta, g: &g }, &old, w, &tab, ssm, &mut core, 16, 32, rows, segs.len() as u32, Some((&prev, row, tail)))?;
                stream.synchronize()?;
                let mut bits: Vec<Vec<u32>> = Vec::new();
                for b in [&qkv, &beta, &g, &core].into_iter().chain(&st) {
                    bits.push(b.to_vec()?.iter().map(|v| v.to_bits()).collect());
                }
                us = us_each(&stream, || {
                    ops.gdn_conv_prep(&stream, sh, &src, &prev, row, &x, (&mut qkv, &mut beta, &mut g), &tab, tail, rows)?;
                    ops.gdn_recur(&stream, &GdnRows { qkv: &qkv, beta: &beta, g: &g }, &old, w, &tab, ssm, &mut core, 16, 32, rows, segs.len() as u32, Some((&prev, row, tail)))
                })?;
                res.push(bits);
            } else {
                ops.conv_state(&stream, &prev, row, &tab, tail, w as u32, segs.len() as u32)?;
                let mut r0 = 0usize;
                for (i, &(n, _, _)) in c.iter().enumerate() {
                    let n_us = n as usize;
                    if n_us > 0 {
                        tmp_state.copy_range_from_async(0, &st[i], 0, 3 * w, &stream)?;
                        let sv = src.view(r0 * row, n_us * row)?;
                        let mut qv = qkv.view_mut(r0 * w, n_us * w)?;
                        qw.conv_silu(&stream, &sv, row, &mut qv, n, &mut tmp_state, &conv, w as u32)?;
                        r0 += n_us;
                    }
                }
                let (a, b) = (ab.view(0, ab.len())?, ab.view(vh, ab.len() - vh)?);
                qw.gdn_prep(&stream, sh, &mut qkv, &b, &a, 2 * vh, &neg_a, &dt_bias, &mut beta, &mut g, rows)?;
                ops.gdn_recur(&stream, &GdnRows { qkv: &qkv, beta: &beta, g: &g }, &old, w, &tab, ssm, &mut core, 16, 32, rows, segs.len() as u32, None)?;
                stream.synchronize()?;
                let mut bits: Vec<Vec<u32>> = Vec::new();
                for b in [&qkv, &beta, &g, &core].into_iter().chain(&st) {
                    bits.push(b.to_vec()?.iter().map(|v| v.to_bits()).collect());
                }
                res.push(bits);
            }
            st.clear();
        }
        let finite = res[0].iter().flatten().all(|b| f32::from_bits(*b).is_finite());
        // values that differ in qkv, beta, g, the output and the states
        let differ: Vec<usize> = res[0].iter().zip(&res[1]).map(|(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count()).collect();
        out.push(exact(
            "astral_q4_gdn_conv_prep_l",
            format!("conversations (rows, first kept, kept) {c:?}: vs single-conversation reference, equal"),
            differ.iter().all(|n| *n == 0) && finite,
            Some(format!("{us:.2} us, differ {differ:?}, finite {finite}")),
        ));
    }
    Ok(())
}
