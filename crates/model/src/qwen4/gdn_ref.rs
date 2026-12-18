// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! CPU reference (f64) for the Qwen4 Gated DeltaNet layer (Q4-06), transcribed from transformers
//! `Qwen4MoeTextGatedDeltaNet` (4906c77) with the token-by-token delta rule.
//!
//! Per token: `[q | k | v] = silu(depthwise causal conv(in_qkv x))` (state: the last kernel - 1
//! inputs), `beta = sigmoid(in_b x)`, `g = -exp(A_log) softplus(in_a x + dt_bias)`. Value head h
//! reads key head `h / (value_heads / key_heads)`: consecutive value heads share a key head
//! (`repeat_interleave`). q and k are L2-normalised (eps 1e-6 inside the root) and q is scaled by
//! `1 / sqrt(key_dim)`. The state S (`[key_dim][value_dim]` per value head) decays by `exp(g)`
//! before the update `S += k (beta (v - S^T k))^T`; the output is `S^T q`. Each value head's output
//! then passes a gated RMSNorm whose weight is used as is (not `1 + w`) and whose gate is
//! `output_gate_type` (sigmoid in the release) of z, and `out_proj`.

use super::config::GateKind;
use super::reference::{matvec, sigmoid, silu};

#[derive(Debug, Clone)]
pub struct Gdn {
    pub hidden: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub kernel: usize,
    pub eps: f64,
    pub gate: GateKind,
    /// `in_proj_qkv.weight`, `[2 key_heads key_dim + value_heads value_dim][hidden]`.
    pub in_qkv: Vec<f64>,
    /// `in_proj_z.weight`, `[value_heads value_dim][hidden]`.
    pub in_z: Vec<f64>,
    /// `in_proj_b.weight`, `[value_heads][hidden]`.
    pub in_b: Vec<f64>,
    /// `in_proj_a.weight`, `[value_heads][hidden]`.
    pub in_a: Vec<f64>,
    /// Depthwise `conv1d.weight`, `[channels][kernel]`.
    pub conv: Vec<f64>,
    pub dt_bias: Vec<f64>,
    pub a_log: Vec<f64>,
    /// Gated-norm weight, `[value_dim]`.
    pub norm: Vec<f64>,
    /// `out_proj.weight`, `[hidden][value_heads value_dim]`.
    pub out: Vec<f64>,
}

/// Conv inputs of the last `kernel - 1` tokens (oldest first, zeros at a request start) and the
/// recurrent state, `[value_heads][key_dim][value_dim]` (zeros at a request start).
#[derive(Debug, Clone, PartialEq)]
pub struct GdnState {
    pub conv: Vec<f64>,
    pub ssm: Vec<f64>,
}

/// `torch.nn.functional.softplus` (beta 1, threshold 20).
fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn l2norm(x: &[f64]) -> Vec<f64> {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
    x.iter().map(|v| v * r).collect()
}

impl Gdn {
    pub fn channels(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }

    pub fn new_state(&self) -> GdnState {
        GdnState { conv: vec![0.0; (self.kernel - 1) * self.channels()], ssm: vec![0.0; self.value_heads * self.key_dim * self.value_dim] }
    }

    /// Layer output (`[tokens][hidden]`) for the sub-layer inputs `x`; calls may split a sequence anywhere.
    pub fn forward(&self, st: &mut GdnState, x: &[f64]) -> Vec<f64> {
        let (c, kd, vd, vh) = (self.channels(), self.key_dim, self.value_dim, self.value_heads);
        assert!(vh.is_multiple_of(self.key_heads) && x.len().is_multiple_of(self.hidden));
        let (kdim, per, scale) = (self.key_heads * kd, vh / self.key_heads, 1.0 / (kd as f64).sqrt());
        let mut line = st.conv.clone();
        let mut out = Vec::with_capacity(x.len());
        for (j, xj) in x.chunks(self.hidden).enumerate() {
            line.extend(matvec(&self.in_qkv, xj, c));
            // Token j sits at row j + kernel - 1 of `line`; tap k reads row j + k.
            let qkv: Vec<f64> = (0..c).map(|ch| silu((0..self.kernel).map(|k| self.conv[ch * self.kernel + k] * line[(j + k) * c + ch]).sum())).collect();
            let z = matvec(&self.in_z, xj, vh * vd);
            let b = matvec(&self.in_b, xj, vh);
            let a = matvec(&self.in_a, xj, vh);
            let mut normed = vec![0.0; vh * vd];
            for h in 0..vh {
                let kh = h / per;
                let q = l2norm(&qkv[kh * kd..(kh + 1) * kd]);
                let k = l2norm(&qkv[kdim + kh * kd..kdim + (kh + 1) * kd]);
                let v = &qkv[2 * kdim + h * vd..2 * kdim + (h + 1) * vd];
                let beta = sigmoid(b[h]);
                let decay = (-self.a_log[h].exp() * softplus(a[h] + self.dt_bias[h])).exp();
                let s = &mut st.ssm[h * kd * vd..(h + 1) * kd * vd];
                s.iter_mut().for_each(|e| *e *= decay);
                let mut o = vec![0.0; vd];
                for (vi, ov) in o.iter_mut().enumerate() {
                    let mem: f64 = (0..kd).map(|d| s[d * vd + vi] * k[d]).sum();
                    let delta = (v[vi] - mem) * beta;
                    for d in 0..kd {
                        s[d * vd + vi] += k[d] * delta;
                    }
                    *ov = (0..kd).map(|d| s[d * vd + vi] * q[d]).sum::<f64>() * scale;
                }
                let r = 1.0 / (o.iter().map(|e| e * e).sum::<f64>() / vd as f64 + self.eps).sqrt();
                for vi in 0..vd {
                    let zg = z[h * vd + vi];
                    let act = match self.gate {
                        GateKind::Silu => silu(zg),
                        GateKind::Sigmoid => sigmoid(zg),
                    };
                    normed[h * vd + vi] = o[vi] * r * self.norm[vi] * act;
                }
            }
            out.extend(matvec(&self.out, &normed, self.hidden));
        }
        st.conv = line[line.len() - (self.kernel - 1) * c..].to_vec();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// float32 rounding of the transformers run (outputs reach about 3).
    const TOL: f64 = 5e-5;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("testdata/gdn_oracle.json")).unwrap()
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

    fn gdn(o: &Value) -> Gdn {
        let c = &o["config"];
        assert_eq!(c["output_gate_type"], "sigmoid");
        Gdn {
            hidden: u(c, "hidden_size"),
            key_heads: u(c, "linear_num_key_heads"),
            value_heads: u(c, "linear_num_value_heads"),
            key_dim: u(c, "linear_key_head_dim"),
            value_dim: u(c, "linear_value_head_dim"),
            kernel: u(c, "linear_conv_kernel_dim"),
            eps: c["rms_norm_eps"].as_f64().unwrap(),
            gate: GateKind::Sigmoid,
            in_qkv: f(o, "in_qkv"),
            in_z: f(o, "in_z"),
            in_b: f(o, "in_b"),
            in_a: f(o, "in_a"),
            conv: f(o, "conv"),
            dt_bias: f(o, "dt_bias"),
            a_log: f(o, "a_log"),
            norm: f(o, "norm"),
            out: f(o, "out_proj"),
        }
    }

    fn run(g: &Gdn, x: &[f64]) -> Vec<f64> {
        g.forward(&mut g.new_state(), x)
    }

    #[test]
    fn matches_transformers() {
        let o = fixture();
        assert_eq!(o["modeling_sha256"], "58a0fbc68429fdf7e6e91062b885dbc44dd1b2970e46566a70abc39425d70c89");
        assert!(o["chunk_vs_recurrent_max_abs"].as_f64().unwrap() < 1e-5, "the fixture's chunked and recurrent paths disagree");
        let g = gdn(&o);
        let d = maxdiff(&run(&g, &f(&o, "x")), &f(&o, "out"));
        assert!(d < TOL, "gdn {d:e}");
    }

    #[test]
    fn chunked_equals_whole() {
        let o = fixture();
        let g = gdn(&o);
        let x = f(&o, "x");
        let mut st = g.new_state();
        let whole = g.forward(&mut st, &x);
        for split in [1usize, 2, 3, 4, 7, 13] {
            let mut s2 = g.new_state();
            let got: Vec<f64> = x.chunks(split * g.hidden).flat_map(|xk| g.forward(&mut s2, xk)).collect();
            assert_eq!(got, whole, "chunks of {split}");
            assert_eq!(s2, st, "state after chunks of {split}");
        }
    }

    /// The gate, norm, head-grouping and state mistakes Q4-06 must catch.
    #[test]
    fn negative_controls() {
        let o = fixture();
        let g = gdn(&o);
        let x = f(&o, "x");
        let want = f(&o, "out");
        let far = |d: f64, what: &str| assert!(d > 100.0 * TOL, "{what} not detected ({d:e})");
        let mut b = g.clone();
        b.gate = GateKind::Silu;
        far(maxdiff(&run(&b, &x), &want), "silu output gate");
        let mut b = g.clone();
        b.norm.iter_mut().for_each(|w| *w += 1.0);
        far(maxdiff(&run(&b, &x), &want), "gated norm with 1 + w");
        // Strided grouping (value head h reads key head h % key_heads) is the consecutive grouping
        // applied to value heads reordered [0, 2, 1, 3]; [1, 0, 3, 2] keeps the pairs and only relabels.
        let permute = |perm: [usize; 4]| {
            let (vd, hid, kdim, kn, cols) = (g.value_dim, g.hidden, 2 * g.key_heads * g.key_dim, g.kernel, g.value_heads * g.value_dim);
            let mut b = g.clone();
            for (p, &h) in perm.iter().enumerate() {
                for r in 0..vd {
                    let (src, dst) = (h * vd + r, p * vd + r);
                    b.in_qkv[(kdim + dst) * hid..(kdim + dst + 1) * hid].copy_from_slice(&g.in_qkv[(kdim + src) * hid..(kdim + src + 1) * hid]);
                    b.conv[(kdim + dst) * kn..(kdim + dst + 1) * kn].copy_from_slice(&g.conv[(kdim + src) * kn..(kdim + src + 1) * kn]);
                    b.in_z[dst * hid..(dst + 1) * hid].copy_from_slice(&g.in_z[src * hid..(src + 1) * hid]);
                    for row in 0..hid {
                        b.out[row * cols + dst] = g.out[row * cols + src];
                    }
                }
                b.in_b[p * hid..(p + 1) * hid].copy_from_slice(&g.in_b[h * hid..(h + 1) * hid]);
                b.in_a[p * hid..(p + 1) * hid].copy_from_slice(&g.in_a[h * hid..(h + 1) * hid]);
                b.dt_bias[p] = g.dt_bias[h];
                b.a_log[p] = g.a_log[h];
            }
            b
        };
        assert_eq!(g.value_heads, 4);
        let same = maxdiff(&run(&permute([1, 0, 3, 2]), &x), &want);
        assert!(same < TOL, "relabelling within pairs changed the output ({same:e})");
        far(maxdiff(&run(&permute([0, 2, 1, 3]), &x), &want), "strided head grouping");
        let half = x.len() / 2;
        // State lost between calls (recurrent state, then conv state).
        let mut st = g.new_state();
        let mut got = g.forward(&mut st, &x[..half]);
        st.ssm.iter_mut().for_each(|e| *e = 0.0);
        got.extend(g.forward(&mut st, &x[half..]));
        far(maxdiff(&got, &want), "recurrent state reset mid-sequence");
        let mut st = g.new_state();
        let mut got = g.forward(&mut st, &x[..half]);
        st.conv.iter_mut().for_each(|e| *e = 0.0);
        got.extend(g.forward(&mut st, &x[half..]));
        far(maxdiff(&got, &want), "conv state reset mid-sequence");
    }
}
