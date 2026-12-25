// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Argmax, sampling and the drafts' selection.

use super::*;

pub(super) fn q4_argmax_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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

/// `astral_ink_sample`: frequencies over 262144 positions of one 24-token distribution against the
/// exact probabilities (chi-square, limit at p = 1e-6 for the kept tokens), with the same counts
/// against a wrong temperature / top_p as the control that must fail; greedy and repeat behaviour.
pub(super) fn sample_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
pub(super) fn df2_select_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
pub(super) fn dsp_commit_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
pub(super) fn ctrl_rms_q8_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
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
