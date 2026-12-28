// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! CPU reference (f64) for Qwen4 QSA (Q4-07): the indexer's block selection and the gated attention
//! over the kept positions, transcribed from transformers `Qwen4MoeTextAttention` and
//! `Qwen4MoeTextQSAIndexer` (4906c77), one request, position = index in the sequence.
//!
//! The query at position p sees 0..=p. Its complete blocks are `[b c, (b + 1) c)` for
//! `b < (p + 1) / c`; the rest (fewer than c positions, ending at p) is the tail and is always kept.
//! A block key is the mean of the raw indexer keys of its c positions (no norm before pooling),
//! RMS-normalised (`1 + w`) and rotated at the block's first position. Its score is
//! `sum_h relu(q_h . key) / sqrt(index_dim)` over the indexer heads, q_h normalised and rotated at p.
//! The top `min(budget / c, blocks)` blocks are kept; on equal scores the lower block wins (torch
//! leaves the order of ties unspecified, so a fixture must not tie at the cut).
//!
//! Attention: `q_proj` gives `[query | gate]` per head; q and k are RMS-normalised per head
//! (`1 + w`) and rotated on their first `rotary_dim` dims (rotate-half layout); query head h reads
//! KV head `h / (heads / kv_heads)`; softmax(`q k / sqrt(head_dim)`) over the kept positions; the
//! result is multiplied by `sigmoid(gate)` and projected by `o_proj`. RoPE angles are rounded as
//! transformers computes them: `f32(position) * f32(inv_freq)` in f32.

use super::reference::{matvec, rms_norm_groups, sigmoid};

/// Deliberate mistakes for the negative controls; the public entry points use `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
enum Fault {
    None,
    RopeAtBlockEnd,
    NoTail,
    NormBeforePool,
    TailAsBlock,
    StridedGqa,
    NoGate,
}

#[derive(Debug, Clone)]
pub struct Qsa {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `head_dim * partial_rotary_factor`; the indexer rotates the same leading dims.
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub eps: f64,
    pub index_heads: usize,
    pub index_dim: usize,
    /// `indexer_compress_ratio`: positions per block.
    pub compress: usize,
    /// `indexer_budget`: positions in the kept blocks.
    pub budget: usize,
    /// `q_proj.weight`, `[heads][query head_dim | gate head_dim][hidden]`.
    pub q_proj: Vec<f64>,
    pub k_proj: Vec<f64>,
    pub v_proj: Vec<f64>,
    /// `o_proj.weight`, `[hidden][heads head_dim]`.
    pub o_proj: Vec<f64>,
    /// `[head_dim]`, shared by every head.
    pub q_norm: Vec<f64>,
    pub k_norm: Vec<f64>,
    /// `index_qk_proj.weight`, `[(index_heads + 1) index_dim][hidden]` (queries, then the one key head).
    pub index_qk: Vec<f64>,
    pub index_q_norm: Vec<f64>,
    pub index_k_norm: Vec<f64>,
}

/// Per position: k (normalised, rotated) and v of every KV head, and the raw indexer key.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct QsaState {
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub index_k: Vec<f64>,
}

/// Rotates the first `rotary` dims of one head in place (rotate-half pairs `i`, `i + rotary / 2`).
pub fn rope(x: &mut [f64], pos: usize, rotary: usize, theta: f64) {
    let half = rotary / 2;
    for i in 0..half {
        let inv = (1.0 / theta.powf((2 * i) as f64 / rotary as f64)) as f32;
        let (s, c) = f64::from(pos as f32 * inv).sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

impl Qsa {
    fn score(&self, qi: &[f64], key: &[f64]) -> f64 {
        qi.chunks(self.index_dim).map(|q| q.iter().zip(key).map(|(a, b)| a * b).sum::<f64>().max(0.0)).sum::<f64>() / (self.index_dim as f64).sqrt()
    }

    fn pooled(&self, rows: &[f64], start: usize, fault: Fault) -> Vec<f64> {
        let (d, n) = (self.index_dim, (rows.len() / self.index_dim) as f64);
        let mut key = if fault == Fault::NormBeforePool {
            let mut acc = vec![0.0; d];
            for r in rows.chunks(d) {
                for (a, v) in acc.iter_mut().zip(rms_norm_groups(r, &self.index_k_norm, d, self.eps)) {
                    *a += v / n;
                }
            }
            acc
        } else {
            let mean: Vec<f64> = (0..d).map(|i| rows.chunks(d).map(|r| r[i]).sum::<f64>() / n).collect();
            rms_norm_groups(&mean, &self.index_k_norm, d, self.eps)
        };
        let at = if fault == Fault::RopeAtBlockEnd { start + rows.len() / d - 1 } else { start };
        rope(&mut key, at, self.rotary_dim, self.rope_theta);
        key
    }

    fn kept_with(&self, st: &QsaState, qi: &[f64], p: usize, fault: Fault) -> Vec<usize> {
        let (c, d, visible) = (self.compress, self.index_dim, p + 1);
        let nb = visible / c;
        let mut blocks: Vec<(f64, usize)> = (0..nb).map(|b| (self.score(qi, &self.pooled(&st.index_k[b * c * d..(b + 1) * c * d], b * c, fault)), b)).collect();
        let tail_block = fault == Fault::TailAsBlock && !visible.is_multiple_of(c);
        if tail_block {
            blocks.push((self.score(qi, &self.pooled(&st.index_k[nb * c * d..visible * d], nb * c, fault)), nb));
        }
        blocks.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut kept: Vec<usize> = blocks.iter().take(self.budget / c).flat_map(|&(_, b)| b * c..((b + 1) * c).min(visible)).collect();
        if fault != Fault::NoTail && !tail_block {
            kept.extend(nb * c..visible);
        }
        kept.sort_unstable();
        kept
    }

    /// Positions the query at `p` attends to, ascending, given its indexer queries (normalised, rotated)
    /// and the raw indexer keys of positions 0..=p in `st`.
    pub fn kept(&self, st: &QsaState, qi: &[f64], p: usize) -> Vec<usize> {
        self.kept_with(st, qi, p, Fault::None)
    }

    /// Layer output (`[tokens][hidden]`) for the sub-layer inputs `x` at the positions after those in `st`.
    pub fn forward(&self, st: &mut QsaState, x: &[f64]) -> Vec<f64> {
        self.forward_with(st, x, Fault::None).0
    }

    /// As [`Self::forward`], also returning each token's kept positions.
    pub fn forward_kept(&self, st: &mut QsaState, x: &[f64]) -> (Vec<f64>, Vec<Vec<usize>>) {
        self.forward_with(st, x, Fault::None)
    }

    fn forward_with(&self, st: &mut QsaState, x: &[f64], fault: Fault) -> (Vec<f64>, Vec<Vec<usize>>) {
        let (hd, id) = (self.head_dim, self.index_dim);
        let kvd = self.kv_heads * hd;
        assert!(self.heads.is_multiple_of(self.kv_heads) && x.len().is_multiple_of(self.hidden) && self.rotary_dim <= hd.min(id));
        let group = self.heads / self.kv_heads;
        let scale = 1.0 / (hd as f64).sqrt();
        let (mut out, mut all_kept) = (Vec::with_capacity(x.len()), Vec::new());
        for xj in x.chunks(self.hidden) {
            let p = st.k.len() / kvd;
            let qg = matvec(&self.q_proj, xj, self.heads * 2 * hd);
            let mut k = rms_norm_groups(&matvec(&self.k_proj, xj, kvd), &self.k_norm.repeat(self.kv_heads), hd, self.eps);
            for kh in k.chunks_mut(hd) {
                rope(kh, p, self.rotary_dim, self.rope_theta);
            }
            st.k.extend(k);
            st.v.extend(matvec(&self.v_proj, xj, kvd));
            let qk = matvec(&self.index_qk, xj, (self.index_heads + 1) * id);
            st.index_k.extend_from_slice(&qk[self.index_heads * id..]);
            let mut qi = rms_norm_groups(&qk[..self.index_heads * id], &self.index_q_norm.repeat(self.index_heads), id, self.eps);
            for q in qi.chunks_mut(id) {
                rope(q, p, self.rotary_dim, self.rope_theta);
            }
            let kept = self.kept_with(st, &qi, p, fault);
            let mut att = vec![0.0; self.heads * hd];
            for h in 0..self.heads {
                let mut q = rms_norm_groups(&qg[h * 2 * hd..h * 2 * hd + hd], &self.q_norm, hd, self.eps);
                rope(&mut q, p, self.rotary_dim, self.rope_theta);
                let kh = if fault == Fault::StridedGqa { h % self.kv_heads } else { h / group };
                let s: Vec<f64> = kept.iter().map(|&j| q.iter().zip(&st.k[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]).map(|(a, b)| a * b).sum::<f64>() * scale).collect();
                let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                let z: f64 = w.iter().sum();
                let o = &mut att[h * hd..(h + 1) * hd];
                for (wj, &j) in w.iter().zip(&kept) {
                    for (oi, vi) in o.iter_mut().zip(&st.v[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]) {
                        *oi += wj / z * vi;
                    }
                }
                if fault != Fault::NoGate {
                    for (oi, g) in o.iter_mut().zip(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]) {
                        *oi *= sigmoid(*g);
                    }
                }
            }
            out.extend(matvec(&self.o_proj, &att, self.hidden));
            all_kept.push(kept);
        }
        (out, all_kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const TOL: f64 = 5e-5;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("testdata/qsa_oracle.json")).unwrap()
    }

    fn f(v: &Value, k: &str) -> Vec<f64> {
        v[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
    }

    fn u(v: &Value, k: &str) -> usize {
        v[k].as_u64().unwrap() as usize
    }

    /// Largest |a - b|; infinite when either side holds a NaN or an infinity (a bare
    /// `fold(0.0, f64::max)` skips NaN, so a NaN output would pass a `d < TOL` check).
    fn maxdiff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| if x.is_finite() && y.is_finite() { (x - y).abs() } else { f64::INFINITY }).fold(0.0, f64::max)
    }

    fn qsa(o: &Value) -> Qsa {
        let c = &o["config"];
        let rp = &c["rope_parameters"];
        assert_eq!(rp["rope_type"], "default");
        let hd = u(c, "head_dim");
        assert_eq!(u(c, "indexer_kv_heads"), 1);
        Qsa {
            hidden: u(c, "hidden_size"),
            heads: u(c, "num_attention_heads"),
            kv_heads: u(c, "num_key_value_heads"),
            head_dim: hd,
            rotary_dim: (hd as f64 * rp["partial_rotary_factor"].as_f64().unwrap()) as usize,
            rope_theta: rp["rope_theta"].as_f64().unwrap(),
            eps: c["rms_norm_eps"].as_f64().unwrap(),
            index_heads: u(c, "indexer_n_heads"),
            index_dim: u(c, "indexer_head_dim"),
            compress: u(c, "indexer_compress_ratio"),
            budget: u(c, "indexer_budget"),
            q_proj: f(o, "q_proj"),
            k_proj: f(o, "k_proj"),
            v_proj: f(o, "v_proj"),
            o_proj: f(o, "o_proj"),
            q_norm: f(o, "q_norm"),
            k_norm: f(o, "k_norm"),
            index_qk: f(o, "index_qk"),
            index_q_norm: f(o, "index_q_norm"),
            index_k_norm: f(o, "index_k_norm"),
        }
    }

    fn selected(o: &Value) -> Vec<Vec<usize>> {
        o["selected"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()).collect()
    }

    #[test]
    fn matches_transformers() {
        let o = fixture();
        assert_eq!(o["modeling_sha256"], "58a0fbc68429fdf7e6e91062b885dbc44dd1b2970e46566a70abc39425d70c89");
        assert!(o["min_topk_gap"].as_f64().unwrap() > 1e-3, "the fixture ties at the top-k cut");
        let q = qsa(&o);
        let (out, kept) = q.forward_kept(&mut QsaState::default(), &f(&o, "x"));
        assert_eq!(kept, selected(&o));
        // Selection is active: late queries keep 2 of up to 6 blocks plus their tail.
        assert!(kept.iter().enumerate().any(|(p, k)| k.len() < p + 1));
        let d = maxdiff(&out, &f(&o, "out"));
        assert!(d < TOL, "qsa {d:e}");
    }

    #[test]
    fn chunked_equals_whole() {
        let o = fixture();
        let q = qsa(&o);
        let x = f(&o, "x");
        let mut st = QsaState::default();
        let whole = q.forward(&mut st, &x);
        for split in [1usize, 2, 3, 4, 5, 8, 13] {
            let mut s2 = QsaState::default();
            let got: Vec<f64> = x.chunks(split * q.hidden).flat_map(|xk| q.forward(&mut s2, xk)).collect();
            assert_eq!(got, whole, "chunks of {split}");
            assert_eq!(s2, st, "state after chunks of {split}");
        }
    }

    /// Selection, partial-group, group-start RoPE, grouping and gate mistakes Q4-07 must catch.
    #[test]
    fn negative_controls() {
        let o = fixture();
        let q = qsa(&o);
        let x = f(&o, "x");
        let want = f(&o, "out");
        let sel = selected(&o);
        for fault in [Fault::RopeAtBlockEnd, Fault::NoTail, Fault::NormBeforePool, Fault::TailAsBlock, Fault::StridedGqa, Fault::NoGate] {
            let (out, kept) = q.forward_with(&mut QsaState::default(), &x, fault);
            let d = maxdiff(&out, &want);
            assert!(d > 100.0 * TOL, "{fault:?} not detected ({d:e})");
            if !matches!(fault, Fault::StridedGqa | Fault::NoGate) {
                assert_ne!(kept, sel, "{fault:?} keeps the same positions");
            }
        }
    }

    /// Equal scores (all zero here) keep the lowest blocks.
    #[test]
    fn ties_keep_lower_blocks() {
        let o = fixture();
        let mut q = qsa(&o);
        q.index_qk.iter_mut().for_each(|w| *w = 0.0);
        let (_, kept) = q.forward_kept(&mut QsaState::default(), &f(&o, "x"));
        assert_eq!(kept[26], vec![0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26]);
        assert_eq!(kept[3], vec![0, 1, 2, 3]);
    }

    #[test]
    fn keep_all_matches_scored_blocks_and_causal_tail_until_the_next_block_closes() {
        use astral_kernels::qwen4::qsa_first_score;
        let mut q = qsa(&fixture());
        q.rotary_dim = 0;
        q.index_k_norm.fill(0.0);
        let qi = vec![1.0; q.index_dim * q.index_heads];
        for (k, c) in [(1usize, 1usize), (2, 3), (512, 4)] {
            q.compress = c;
            q.budget = k * c;
            let first = qsa_first_score(k as u32, c as u32) as usize;
            // The (K+1)st block wins outright. The prior blocks tie, so the last of them must be dropped.
            let mut st = QsaState { index_k: vec![0.0; (q.budget + 2 * c) * q.index_dim], ..Default::default() };
            st.index_k[q.budget * q.index_dim..(q.budget + c) * q.index_dim].fill(1.0);
            for n in (1..=c).chain(q.budget - c + 1..q.budget + 2 * c) {
                let scored = q.kept(&st, &qi, n - 1);
                let all: Vec<_> = (0..n).collect();
                assert_eq!(n - 1 < first, scored == all, "K {k} c {c} visible {n}");
                if n > q.budget && n < q.budget + c {
                    assert_eq!(&scored[q.budget..], &all[q.budget..]);
                }
                if n >= q.budget + c {
                    assert_eq!(scored, (0..q.budget - c).chain(q.budget..n).collect::<Vec<_>>());
                }
            }
        }
        assert_eq!(qsa_first_score(512, 4), 2051);
        assert_eq!(qsa_first_score(u32::MAX, 4), 0);
        assert_eq!(qsa_first_score(512, u32::MAX), 0);
    }
}
