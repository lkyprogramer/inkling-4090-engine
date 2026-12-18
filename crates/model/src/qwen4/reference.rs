// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! CPU reference (f64) for the Qwen4 four-stream gated residual and the PLE layer (Q4-05),
//! transcribed from transformers `modeling_qwen4_moe.py` (4906c77, sha256 `58a0fbc6…`).
//!
//! A token carries `streams` copies of the hidden state, stream-major (`[stream][hidden]`); the
//! embedding is repeated into every stream. Before each sub-layer a [`GatedResidual`] normalises
//! every stream on its own (RMSNorm scaled by `1 + w`), weighs the normalised streams by
//! `sigmoid(up · silu(down · n / streams))` and averages them into the sub-layer input. The
//! sub-layer output is added back to the *unnormalised* streams, stream k scaled by
//! `2 sigmoid(inject_k · n / streams)` ([`inject`]). The model ends with the same gate without
//! inject weights (the mixer) and has no separate final norm. A layer listed in `ple_layer_ids`
//! first adds a [`PleLayer`] output to its input streams.
//!
//! These are semantic oracles for the CUDA entries: activation and table rounding (bf16, FP8)
//! belongs to the numerics profiles, not here.

use super::ple_hash::PleHash;
use std::sync::Arc;

pub(crate) fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `W x` for a row-major `[out][x.len()]` weight.
pub(crate) fn matvec(w: &[f64], x: &[f64], out: usize) -> Vec<f64> {
    let n = x.len();
    assert_eq!(w.len(), out * n, "weight is not [{out}][{n}]");
    w.chunks(n).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// RMSNorm over each consecutive `group` of `x`, scaled by `1 + w` (`Qwen4MoeTextRMSNorm`).
pub fn rms_norm_groups(x: &[f64], w: &[f64], group: usize, eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), w.len());
    assert!(group > 0 && x.len().is_multiple_of(group));
    let mut y = Vec::with_capacity(x.len());
    for (xs, ws) in x.chunks(group).zip(w.chunks(group)) {
        let r = 1.0 / (xs.iter().map(|v| v * v).sum::<f64>() / group as f64 + eps).sqrt();
        y.extend(xs.iter().zip(ws).map(|(v, w)| v * r * (1.0 + w)));
    }
    y
}

/// `Qwen4MoeTextGatedResidual`; `inject` is `None` for the final mixer.
#[derive(Debug, Clone)]
pub struct GatedResidual {
    pub streams: usize,
    pub hidden: usize,
    pub lowrank: usize,
    pub eps: f64,
    /// `hc_norm.weight`, `[streams * hidden]`.
    pub norm: Vec<f64>,
    /// `input_mix_weight_down.weight`, `[lowrank][streams * hidden]`.
    pub down: Vec<f64>,
    /// `input_mix_weight_up.weight`, `[streams * hidden][lowrank]`.
    pub up: Vec<f64>,
    /// `block_inject_weight.weight`, `[streams][streams * hidden]`.
    pub inject: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mixed {
    /// Sub-layer input, `[hidden]`.
    pub input: Vec<f64>,
    /// Per-stream scale of the sub-layer output, `[streams]` (`None` for the mixer).
    pub inject: Option<Vec<f64>>,
}

impl GatedResidual {
    /// One token's streams (`[streams * hidden]`) to the sub-layer input and inject weights.
    pub fn forward(&self, x: &[f64]) -> Mixed {
        let (s, h) = (self.streams, self.hidden);
        assert_eq!(x.len(), s * h);
        let n = rms_norm_groups(x, &self.norm, h, self.eps);
        let a: Vec<f64> = matvec(&self.down, &n, self.lowrank).into_iter().map(|v| silu(v / s as f64)).collect();
        let g: Vec<f64> = matvec(&self.up, &a, s * h).into_iter().map(sigmoid).collect();
        let input = (0..h).map(|i| (0..s).map(|k| g[k * h + i] * n[k * h + i]).sum::<f64>() / s as f64).collect();
        let inject = self.inject.as_ref().map(|w| matvec(w, &n, s).into_iter().map(|v| 2.0 * sigmoid(v / s as f64)).collect());
        Mixed { input, inject }
    }
}

/// Adds a sub-layer output to every unnormalised stream: `x[k][i] += out[i] * w[k]`.
pub fn inject(x: &mut [f64], out: &[f64], w: &[f64]) {
    let h = out.len();
    assert_eq!(x.len(), w.len() * h);
    for (xs, wk) in x.chunks_mut(h).zip(w) {
        for (v, o) in xs.iter_mut().zip(out) {
            *v += o * wk;
        }
    }
}

/// Rows of the PLE n-gram table: in memory for fixtures, read on demand for the release's 160M rows.
pub trait TableRows: std::fmt::Debug + Send + Sync {
    /// Row `r` (`head_dim` values).
    fn row(&self, r: usize) -> Vec<f64>;
}

#[derive(Debug, Clone)]
pub struct DenseTable {
    pub head_dim: usize,
    /// `[rows][head_dim]`.
    pub data: Vec<f64>,
}

impl TableRows for DenseTable {
    fn row(&self, r: usize) -> Vec<f64> {
        self.data[r * self.head_dim..(r + 1) * self.head_dim].to_vec()
    }
}

/// `Qwen4MoeTextPLELayer` with its n-gram embedding.
#[derive(Debug, Clone)]
pub struct PleLayer {
    pub streams: usize,
    pub hidden: usize,
    pub eps: f64,
    pub hash: PleHash,
    /// Width of one table row (`ple_embed_dim / heads`).
    pub head_dim: usize,
    /// `ngram_embedding.weight`, `[rows][head_dim]`.
    pub table: Arc<dyn TableRows>,
    /// `key_proj.weight`, `[streams * hidden][embed]`.
    pub key_proj: Vec<f64>,
    /// `value_proj.weight`, `[hidden][embed]`.
    pub value_proj: Vec<f64>,
    pub norm_key: Vec<f64>,
    pub norm_query: Vec<f64>,
    pub norm_conv: Vec<f64>,
    /// Depthwise `conv1d.weight`, `[streams * hidden][kernel]`.
    pub conv: Vec<f64>,
    pub kernel: usize,
    /// `ngram_size` in transformers.
    pub dilation: usize,
}

/// What a session carries between calls: the last `ngram - 1` tokens (EOS before the first) and
/// the last `(kernel - 1) * dilation` conv inputs, oldest first (zeros before the first).
#[derive(Debug, Clone, PartialEq)]
pub struct PleState {
    pub history: Vec<i64>,
    pub conv: Vec<f64>,
}

impl PleLayer {
    pub fn channels(&self) -> usize {
        self.streams * self.hidden
    }

    pub fn embed(&self) -> usize {
        self.hash.heads() * self.head_dim
    }

    pub fn new_state(&self) -> PleState {
        PleState { history: vec![self.hash.eos; self.hash.ngram - 1], conv: vec![0.0; (self.kernel - 1) * self.dilation * self.channels()] }
    }

    /// Concatenated table rows, `[tokens][embed]` (n-gram size 2 heads first); advances the token history.
    pub fn embeddings(&self, state: &mut PleState, tokens: &[i64]) -> Vec<f64> {
        let d = self.head_dim;
        let mut e = Vec::with_capacity(tokens.len() * self.embed());
        for r in self.hash.ids(&mut state.history, tokens) {
            let row = self.table.row(usize::try_from(r).expect("PLE row id is negative"));
            assert_eq!(row.len(), d, "PLE row {r}");
            e.extend(row);
        }
        e
    }

    /// PLE output for `tokens` given the streams `x` they enter the layer with (`[tokens][streams * hidden]`);
    /// the caller adds it to `x`. Calls may split a sequence anywhere: `state` carries the rest.
    pub fn forward(&self, state: &mut PleState, x: &[f64], tokens: &[i64]) -> Vec<f64> {
        let (s, h, c, e) = (self.streams, self.hidden, self.channels(), self.embed());
        let t = tokens.len();
        assert_eq!(x.len(), t * c);
        let emb = self.embeddings(state, tokens);
        let hist = (self.kernel - 1) * self.dilation;
        let mut line = state.conv.clone();
        let mut out = Vec::with_capacity(t * c);
        for (em, xj) in emb.chunks(e).zip(x.chunks(c)) {
            let key = rms_norm_groups(&matvec(&self.key_proj, em, c), &self.norm_key, h, self.eps);
            let value = matvec(&self.value_proj, em, h);
            let query = rms_norm_groups(xj, &self.norm_query, h, self.eps);
            let mut gated = vec![0.0; c];
            for k in 0..s {
                let dot = (0..h).map(|i| key[k * h + i] * query[k * h + i]).sum::<f64>() / (h as f64).sqrt();
                // torch.sign(0) is 0, f64::signum(0.0) is 1.
                let sign = if dot == 0.0 { 0.0 } else { dot.signum() };
                let g = sigmoid(dot.abs().max(1e-6).sqrt() * sign);
                for (o, v) in gated[k * h..(k + 1) * h].iter_mut().zip(&value) {
                    *o = g * v;
                }
            }
            line.extend(rms_norm_groups(&gated, &self.norm_conv, h, self.eps));
            out.extend(gated);
        }
        for j in 0..t {
            for ch in 0..c {
                let acc: f64 = (0..self.kernel).map(|k| self.conv[ch * self.kernel + k] * line[(hist + j - (self.kernel - 1 - k) * self.dilation) * c + ch]).sum();
                out[j * c + ch] += silu(acc);
            }
        }
        state.conv = line[line.len() - hist * c..].to_vec();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// Within float32 rounding of the transformers run (inputs and weights are exact f32 values).
    const TOL: f64 = 2e-5;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("testdata/hcple_oracle.json")).unwrap()
    }

    fn f(v: &Value, k: &str) -> Vec<f64> {
        v[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
    }

    fn i(v: &Value, k: &str) -> Vec<i64> {
        v[k].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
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

    fn gr(o: &Value, k: &str, inject: bool) -> GatedResidual {
        let c = &o["config"];
        let g = &o[k];
        GatedResidual {
            streams: u(c, "hc_count"),
            hidden: u(c, "hidden_size"),
            lowrank: u(c, "hc_lowrank"),
            eps: c["rms_norm_eps"].as_f64().unwrap(),
            norm: f(g, "norm"),
            down: f(g, "down"),
            up: f(g, "up"),
            inject: inject.then(|| f(g, "inject")),
        }
    }

    fn ple(o: &Value) -> PleLayer {
        let c = &o["config"];
        let p = &o["ple"];
        let hash = PleHash {
            ngram: u(c, "ngram_size"),
            heads_per_ngram: u(c, "heads_per_ngram"),
            eos: c["eos_token_id"].as_i64().unwrap(),
            multipliers: i(p, "multipliers"),
            head_sizes: i(p, "head_sizes"),
            head_offsets: i(p, "head_offsets"),
        };
        let head_dim = u(c, "ple_embed_dim") / hash.heads();
        PleLayer {
            streams: u(c, "hc_count"),
            hidden: u(c, "hidden_size"),
            eps: c["rms_norm_eps"].as_f64().unwrap(),
            hash,
            head_dim,
            table: Arc::new(DenseTable { head_dim, data: f(p, "table") }),
            key_proj: f(p, "key_proj"),
            value_proj: f(p, "value_proj"),
            norm_key: f(p, "norm_key"),
            norm_query: f(p, "norm_query"),
            norm_conv: f(p, "norm_conv"),
            conv: f(p, "conv"),
            kernel: u(p, "kernel"),
            dilation: u(p, "dilation"),
        }
    }

    /// (sub-layer inputs, inject weights) of every token.
    fn gr_all(g: &GatedResidual, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for xt in x.chunks(g.streams * g.hidden) {
            let m = g.forward(xt);
            a.extend(m.input);
            b.extend(m.inject.unwrap_or_default());
        }
        (a, b)
    }

    #[test]
    fn fixture_identity() {
        let o = fixture();
        assert_eq!(o["modeling_sha256"], "58a0fbc68429fdf7e6e91062b885dbc44dd1b2970e46566a70abc39425d70c89");
        let p = ple(&o);
        assert_eq!((p.kernel, p.dilation, p.hash.ngram), (4, 3, 3), "release structure: kernel 4, dilation = ngram_size = 3");
        assert_eq!(p.hash.heads() * p.head_dim, u(&o["config"], "ple_embed_dim"));
        assert_eq!(f(&o["ple"], "table").len(), u(&o["ple"], "rows") * p.head_dim);
        assert!(p.hash.problems(40, u(&o["ple"], "rows") as u64, 8).is_empty(), "{:?}", p.hash.problems(40, u(&o["ple"], "rows") as u64, 8));
        // The stored constants are the ones derive() computes for this configuration.
        assert_eq!(super::super::ple_hash::derive(40, 3, 2, 0, 1234, 31, 7), p.hash);
    }

    #[test]
    fn gated_residual_matches_transformers() {
        let o = fixture();
        let x = f(&o["gr"], "x");
        let (mixed, w) = gr_all(&gr(&o, "gr", true), &x);
        let (dm, dw) = (maxdiff(&mixed, &f(&o["gr"], "mixed")), maxdiff(&w, &f(&o["gr"], "inject_w")));
        assert!(dm < TOL && dw < TOL, "mixed {dm:e}, inject {dw:e}");
        let (mixed2, none) = gr_all(&gr(&o, "mixer", false), &x);
        assert!(none.is_empty());
        let d2 = maxdiff(&mixed2, &f(&o["mixer"], "mixed"));
        assert!(d2 < TOL, "mixer {d2:e}");
    }

    /// The mistakes Q4-05 must catch each move the result far outside the tolerance.
    #[test]
    fn gated_residual_negative_controls() {
        let o = fixture();
        let g = gr(&o, "gr", true);
        let (s, h) = (g.streams, g.hidden);
        let x = f(&o["gr"], "x");
        let want = f(&o["gr"], "mixed");
        let want_w = f(&o["gr"], "inject_w");
        let far = |d: f64, what: &str| assert!(d > 100.0 * TOL, "{what} not detected ({d:e})");
        // Streams read hidden-major ([hidden][stream]) instead of stream-major.
        let tr: Vec<f64> = x.chunks(s * h).flat_map(|t| (0..s * h).map(move |j| t[(j % h) * s + j / h])).collect();
        far(maxdiff(&gr_all(&g, &tr).0, &want), "hidden-major streams");
        // Two streams swapped.
        let sw: Vec<f64> = x.chunks(s * h).flat_map(|t| [&t[h..2 * h], &t[..h], &t[2 * h..]].concat()).collect();
        far(maxdiff(&gr_all(&g, &sw).1, &want_w), "streams 0 and 1 swapped");
        // Norm scaled by w instead of 1 + w.
        let mut b = g.clone();
        b.norm.iter_mut().for_each(|v| *v -= 1.0);
        far(maxdiff(&gr_all(&b, &x).0, &want), "norm without 1 + w");
        // One norm over all streams instead of one per stream.
        let one = |t: &[f64]| rms_norm_groups(t, &g.norm, s * h, g.eps);
        let n0 = rms_norm_groups(&x[..s * h], &g.norm, h, g.eps);
        far(maxdiff(&one(&x[..s * h]), &n0), "single norm group");
        // Missing 1 / streams before the silu.
        let mut d = g.clone();
        d.down.iter_mut().for_each(|v| *v *= s as f64);
        far(maxdiff(&gr_all(&d, &x).0, &want), "down not divided by streams");
    }

    #[test]
    fn inject_adds_to_unnormalised_streams() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        inject(&mut x, &[10.0, 20.0], &[0.5, 1.0, 2.0]);
        assert_eq!(x, vec![6.0, 12.0, 13.0, 24.0, 25.0, 46.0]);
    }

    #[test]
    fn ple_matches_transformers() {
        let o = fixture();
        let p = ple(&o);
        let toks = i(&o["ple"], "tokens");
        let x = f(&o["ple"], "x");
        let mut st = p.new_state();
        let emb = p.embeddings(&mut st.clone(), &toks);
        assert_eq!(maxdiff(&emb, &f(&o["ple"], "emb")), 0.0, "table rows are gathered exactly");
        let out = p.forward(&mut st, &x, &toks);
        let d = maxdiff(&out, &f(&o["ple"], "out"));
        assert!(d < TOL, "ple {d:e}");
    }

    #[test]
    fn ple_chunked_equals_whole() {
        let o = fixture();
        let p = ple(&o);
        let toks = i(&o["ple"], "tokens");
        let x = f(&o["ple"], "x");
        let c = p.channels();
        let mut st = p.new_state();
        let whole = p.forward(&mut st, &x, &toks);
        for split in [1usize, 2, 3, 5, 7, 9, 10] {
            let mut s2 = p.new_state();
            let mut got = Vec::new();
            for (tk, xk) in toks.chunks(split).zip(x.chunks(split * c)) {
                got.extend(p.forward(&mut s2, xk, tk));
            }
            assert_eq!(got, whole, "chunks of {split}");
            assert_eq!(s2, st, "state after chunks of {split}");
        }
        assert_eq!(st.conv.len(), 9 * c);
        assert_eq!(st.history, toks[toks.len() - 2..].to_vec());
    }

    #[test]
    fn ple_negative_controls() {
        let o = fixture();
        let p = ple(&o);
        let toks = i(&o["ple"], "tokens");
        let x = f(&o["ple"], "x");
        let want = f(&o["ple"], "out");
        let run = |q: &PleLayer| q.forward(&mut q.new_state(), &x, &toks);
        let far = |d: f64, what: &str| assert!(d > 100.0 * TOL, "{what} not detected ({d:e})");
        for dil in [1usize, 2, 4] {
            let mut q = p.clone();
            q.dilation = dil;
            far(maxdiff(&run(&q), &want), &format!("dilation {dil}"));
        }
        let mut q = p.clone();
        q.hash.multipliers[1] += 2;
        far(maxdiff(&run(&q), &want), "wrong hash multiplier");
        let mut q = p.clone();
        q.hash.head_offsets.iter_mut().skip(1).for_each(|v| *v += 1);
        far(maxdiff(&run(&q), &want), "head offsets shifted");
        // A token after EOS keeping its context (no reset).
        let mut q = p.clone();
        q.hash.eos = -1;
        far(maxdiff(&run(&q), &want), "EOS reset missing");
        // Query from the stream-0 copy for every stream.
        let mut x0 = x.clone();
        let (s, h) = (p.streams, p.hidden);
        for t in x0.chunks_mut(s * h) {
            let first = t[..h].to_vec();
            for k in 1..s {
                t[k * h..(k + 1) * h].copy_from_slice(&first);
            }
        }
        far(maxdiff(&p.forward(&mut p.new_state(), &x0, &toks), &want), "one query for all streams");
        // A history that does not start as EOS.
        let mut st = p.new_state();
        st.history = vec![0; 2];
        far(maxdiff(&p.forward(&mut st, &x, &toks), &want), "history not EOS at the request start");
    }
}
