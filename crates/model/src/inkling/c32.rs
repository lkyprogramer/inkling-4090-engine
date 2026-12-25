// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Load-time FP32 additive C32 controller deltas for Inkling core layers.
//!
//! When `ASTRAL_C32_DELTA` is set, a single safetensors file supplies additive deltas for every
//! core layer's `msg_query` (`[n_core, 4, dim]`) and per-port (`q`, `k`, `v`, `mlp` -> `ffn`)
//! controller projections (`down_proj`, `message_gate_proj`, `forget_gate_proj`). All parsing,
//! validation, and addition happen on the host in `f32` before GPU upload.

use super::bad;
use astral_core::Result;
use astral_loader::safetensors::Safetensors;
use std::collections::BTreeSet;
use std::path::Path;

const MSG_QUERY_KEY: &str = "model.message_input.delta_query";

/// Port mapping `(hf_port, gguf_port)` in Inkling controller slot order `[0, 1, 2, 3]`.
pub(super) const PORTS: [(&str, &str); 4] = [("q", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")];

#[derive(Debug)]
struct PortDelta {
    /// `[rank, 2 * dim]`, row-major (`[x_cols | msg_cols]`).
    down: Vec<f32>,
    /// `[dim, rank]`, row-major (first half of `gain_forget`).
    gain: Vec<f32>,
    /// `[dim, rank]`, row-major (second half of `gain_forget`).
    forget: Vec<f32>,
}

/// Validated FP32 controller deltas indexed by `li = layer - core_start`.
#[derive(Debug)]
pub(super) struct C32Delta {
    pub(super) core_start: usize,
    pub(super) core_end: usize,
    pub(super) dim: usize,
    pub(super) rank: usize,
    /// Per core layer, `[4 * dim]` in port order `[q, k, v, ffn]`.
    msg_query: Vec<Vec<f32>>,
    /// Per core layer, per port `[q, k, v, ffn]`.
    layers: Vec<[PortDelta; 4]>,
    max_abs: f32,
}

fn check_finite(values: &[f32], name: &str) -> Result<f32> {
    let mut max_abs = 0.0f32;
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(bad(format!("c32 delta {name}: non-finite value {v} at index {i}")));
        }
        max_abs = max_abs.max(v.abs());
    }
    Ok(max_abs)
}

fn read_checked(st: &Safetensors, name: &str, expected_shape: &[u64]) -> Result<(Vec<f32>, f32)> {
    let t = st.tensor(name).ok_or_else(|| bad(format!("c32 delta: missing tensor {name}")))?;
    if !matches!(t.dtype.as_str(), "F32" | "BF16" | "F16") {
        return Err(bad(format!("c32 delta {name}: unsupported dtype {}, expected F32, BF16, or F16", astral_core::printable_error(&t.dtype))));
    }
    if t.shape != expected_shape {
        return Err(bad(format!("c32 delta {name}: shape {:?}, expected {expected_shape:?}", t.shape)));
    }
    let values = st.read_f32(t)?;
    let expected_len = expected_shape
        .iter()
        .try_fold(1usize, |acc, &d| usize::try_from(d).ok().and_then(|d| acc.checked_mul(d)))
        .ok_or_else(|| bad(format!("c32 delta {name}: shape {expected_shape:?} overflows usize")))?;
    if values.len() != expected_len {
        return Err(bad(format!("c32 delta {name}: got {} elements, expected {expected_len}", values.len())));
    }
    let max_abs = check_finite(&values, name)?;
    Ok((values, max_abs))
}

/// Elementwise `base += delta` in `f32`, failing closed on length mismatch or non-finite values.
/// Zero deltas leave `base` bitwise untouched (preserving `-0.0` sign bits).
fn add_delta(base: &mut [f32], delta: &[f32], label: &str) -> Result<()> {
    if base.len() != delta.len() {
        return Err(bad(format!("c32 delta {label}: base length {} != delta length {}", base.len(), delta.len())));
    }
    for (i, (b, &d)) in base.iter_mut().zip(delta).enumerate() {
        if !b.is_finite() {
            return Err(bad(format!("c32 delta {label}: non-finite base value {} at index {i}", *b)));
        }
        if !d.is_finite() {
            return Err(bad(format!("c32 delta {label}: non-finite delta value {d} at index {i}")));
        }
        if d == 0.0 {
            continue;
        }
        let sum = *b + d;
        if !sum.is_finite() {
            return Err(bad(format!("c32 delta {label}: non-finite sum {sum} at index {i}")));
        }
        *b = sum;
    }
    Ok(())
}

impl C32Delta {
    pub(super) fn load(path: &Path, core_start: usize, core_end: usize, dim: usize, rank: usize) -> Result<Self> {
        if core_start >= core_end {
            return Err(bad(format!("c32 delta: invalid core layer range {core_start}..{core_end}")));
        }
        if dim == 0 || rank == 0 {
            return Err(bad(format!("c32 delta: dim ({dim}) and rank ({rank}) must be positive")));
        }
        let n_core = core_end - core_start;
        let dim2 = dim.checked_mul(2).ok_or_else(|| bad(format!("c32 delta: 2 * dim ({dim}) overflows usize")))?;
        let mq_stride = dim.checked_mul(4).ok_or_else(|| bad(format!("c32 delta: 4 * dim ({dim}) overflows usize")))?;
        let _ = n_core.checked_mul(mq_stride).ok_or_else(|| bad("c32 delta: delta_query size overflows usize".into()))?;
        let _ = rank.checked_mul(dim2).ok_or_else(|| bad("c32 delta: down_proj size overflows usize".into()))?;
        let _ = dim.checked_mul(rank).ok_or_else(|| bad("c32 delta: gate_proj size overflows usize".into()))?;

        let st = Safetensors::open(path)?;

        let mut expected_keys = BTreeSet::new();
        expected_keys.insert(MSG_QUERY_KEY.to_string());
        for layer in core_start..core_end {
            for (hf_port, _) in PORTS {
                expected_keys.insert(format!("model.layers.{layer}.{hf_port}_message_gate.down_proj.delta"));
                expected_keys.insert(format!("model.layers.{layer}.{hf_port}_message_gate.message_gate_proj.delta"));
                expected_keys.insert(format!("model.layers.{layer}.{hf_port}_message_gate.forget_gate_proj.delta"));
            }
        }
        for name in st.names() {
            if !expected_keys.contains(name) {
                return Err(bad(format!("c32 delta: unexpected extra tensor {}", astral_core::printable_error(name))));
            }
        }

        let (mq_all, mut max_abs) = read_checked(&st, MSG_QUERY_KEY, &[n_core as u64, 4, dim as u64])?;
        let msg_query: Vec<Vec<f32>> = mq_all.chunks_exact(mq_stride).map(|s| s.to_vec()).collect();

        let down_shape = [rank as u64, dim2 as u64];
        let gate_shape = [dim as u64, rank as u64];
        let mut layers = Vec::with_capacity(n_core);
        for layer in core_start..core_end {
            let mut ports = Vec::with_capacity(PORTS.len());
            for (hf_port, _) in PORTS {
                let prefix = format!("model.layers.{layer}.{hf_port}_message_gate");
                let (down, d_max) = read_checked(&st, &format!("{prefix}.down_proj.delta"), &down_shape)?;
                let (gain, g_max) = read_checked(&st, &format!("{prefix}.message_gate_proj.delta"), &gate_shape)?;
                let (forget, f_max) = read_checked(&st, &format!("{prefix}.forget_gate_proj.delta"), &gate_shape)?;
                max_abs = max_abs.max(d_max).max(g_max).max(f_max);
                ports.push(PortDelta { down, gain, forget });
            }
            let ports: [PortDelta; 4] = ports.try_into().map_err(|_| bad("c32 delta: expected 4 ports".into()))?;
            layers.push(ports);
        }

        Ok(Self { core_start, core_end, dim, rank, msg_query, layers, max_abs })
    }

    pub(super) fn key_count(&self) -> usize {
        1 + (self.core_end - self.core_start) * PORTS.len() * 3
    }

    pub(super) fn max_abs(&self) -> f32 {
        self.max_abs
    }

    pub(super) fn apply_msg_query(&self, li: usize, base: &mut [f32]) -> Result<()> {
        let delta = self.msg_query.get(li).ok_or_else(|| bad(format!("c32 delta: core layer index {li} out of range")))?;
        add_delta(base, delta, &format!("blk.{}.loop_msg_query.weight", self.core_start + li))
    }

    pub(super) fn apply_down(&self, li: usize, port: usize, base: &mut [f32]) -> Result<()> {
        let p = self.layers.get(li).and_then(|l| l.get(port)).ok_or_else(|| bad(format!("c32 delta: (layer {li}, port {port}) out of range")))?;
        add_delta(base, &p.down, &format!("blk.{}.loop_{}_ctrl_down.weight", self.core_start + li, PORTS[port].1))
    }

    pub(super) fn apply_gain_forget(&self, li: usize, port: usize, base: &mut [f32]) -> Result<()> {
        let p = self.layers.get(li).and_then(|l| l.get(port)).ok_or_else(|| bad(format!("c32 delta: (layer {li}, port {port}) out of range")))?;
        let half = self.dim * self.rank;
        let expected = 2 * half;
        if base.len() != expected {
            return Err(bad(format!("c32 delta blk.{}.loop_{}_ctrl_gain_forget: base length {} != {expected}", self.core_start + li, PORTS[port].1, base.len())));
        }
        let layer = self.core_start + li;
        let gg = PORTS[port].1;
        add_delta(&mut base[..half], &p.gain, &format!("blk.{layer}.loop_{gg}_ctrl_gain.weight"))?;
        add_delta(&mut base[half..], &p.forget, &format!("blk.{layer}.loop_{gg}_ctrl_forget.weight"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs::File;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

    struct TempFile(PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    enum TensorData {
        F32(Vec<u64>, Vec<f32>),
        Bf16(Vec<u64>, Vec<u16>),
        F16(Vec<u64>, Vec<u16>),
        I32(Vec<u64>, Vec<i32>),
    }

    fn write_safetensors(tag: &str, tensors: BTreeMap<String, TensorData>) -> TempFile {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("astral-c32-{tag}-{}-{id}.safetensors", std::process::id()));
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, data) in tensors {
            let start = body.len();
            let (dtype, shape) = match data {
                TensorData::F32(shape, vals) => {
                    for v in vals {
                        body.extend_from_slice(&v.to_le_bytes());
                    }
                    ("F32", shape)
                }
                TensorData::Bf16(shape, vals) => {
                    for v in vals {
                        body.extend_from_slice(&v.to_le_bytes());
                    }
                    ("BF16", shape)
                }
                TensorData::F16(shape, vals) => {
                    for v in vals {
                        body.extend_from_slice(&v.to_le_bytes());
                    }
                    ("F16", shape)
                }
                TensorData::I32(shape, vals) => {
                    for v in vals {
                        body.extend_from_slice(&v.to_le_bytes());
                    }
                    ("I32", shape)
                }
            };
            let end = body.len();
            header.insert(name, serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }));
        }
        let hdr = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(&path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr).unwrap();
        f.write_all(&body).unwrap();
        TempFile(path)
    }

    fn zero_delta_map(core_start: usize, core_end: usize, dim: usize, rank: usize) -> BTreeMap<String, TensorData> {
        let n_core = core_end - core_start;
        let mut m = BTreeMap::new();
        m.insert(MSG_QUERY_KEY.to_string(), TensorData::F32(vec![n_core as u64, 4, dim as u64], vec![0.0; n_core * 4 * dim]));
        for layer in core_start..core_end {
            for (hf_port, _) in PORTS {
                let p = format!("model.layers.{layer}.{hf_port}_message_gate");
                m.insert(format!("{p}.down_proj.delta"), TensorData::F32(vec![rank as u64, (2 * dim) as u64], vec![0.0; rank * 2 * dim]));
                m.insert(format!("{p}.message_gate_proj.delta"), TensorData::F32(vec![dim as u64, rank as u64], vec![0.0; dim * rank]));
                m.insert(format!("{p}.forget_gate_proj.delta"), TensorData::F32(vec![dim as u64, rank as u64], vec![0.0; dim * rank]));
            }
        }
        m
    }

    /// Host reference matching `astral_ink_ctrl_down` and `astral_ink_ctrl_combine`.
    fn ref_ctrl(wd: &[f32], wgf: &[f32], x: &[f32], msg: &[f32], dim: usize, rank: usize) -> Vec<f32> {
        let sx: f32 = x.iter().map(|&a| a * a).sum();
        let sm: f32 = msg.iter().map(|&b| b * b).sum();
        let rx = 1.0f32 / (sx / dim as f32 + 1e-6f32).sqrt();
        let rm = 1.0f32 / (sm / dim as f32 + 1e-6f32).sqrt();
        let mut cd = vec![0.0f32; rank];
        for (r, slot) in cd.iter_mut().enumerate() {
            let w = &wd[r * 2 * dim..(r + 1) * 2 * dim];
            let dx: f32 = w[..dim].iter().zip(x).map(|(&wi, &a)| wi * a).sum();
            let dm: f32 = w[dim..].iter().zip(msg).map(|(&wi, &b)| wi * b).sum();
            *slot = dx * rx + dm * rm;
        }
        let mut out = vec![0.0f32; dim];
        for n in 0..dim {
            let wg = &wgf[n * rank..(n + 1) * rank];
            let wf = &wgf[(dim + n) * rank..(dim + n + 1) * rank];
            let g: f32 = wg.iter().zip(&cd).map(|(&wi, &c)| wi * c).sum();
            let f: f32 = wf.iter().zip(&cd).map(|(&wi, &c)| wi * c).sum();
            out[n] = (x[n] - f.tanh() * x[n]) + g.tanh() * msg[n];
        }
        out
    }

    fn set_f32(m: &mut BTreeMap<String, TensorData>, key: &str, idx: usize, val: f32) {
        if let Some(TensorData::F32(_, v)) = m.get_mut(key) {
            v[idx] = val;
        } else {
            panic!("missing F32 key {key}");
        }
    }

    #[test]
    fn zero_delta_preserves_base_bitwise() {
        let (cs, ce, dim, rank) = (6, 8, 4, 3);
        let f = write_safetensors("zero", zero_delta_map(cs, ce, dim, rank));
        let delta = C32Delta::load(&f.0, cs, ce, dim, rank).unwrap();
        assert_eq!(delta.key_count(), 1 + (ce - cs) * 4 * 3);
        assert_eq!(delta.max_abs(), 0.0);

        let mq_orig: Vec<f32> = (0..4 * dim)
            .map(|i| {
                if i == 0 {
                    -0.0
                } else if i == 1 {
                    f32::MIN_POSITIVE / 2.0
                } else {
                    -(i as f32) * 0.125
                }
            })
            .collect();
        let down_orig: Vec<f32> = (0..rank * 2 * dim).map(|i| if i == 3 { -0.0 } else { (i as f32) * 0.0625 - 1.0 }).collect();
        let gf_orig: Vec<f32> = (0..2 * dim * rank).map(|i| if i == dim * rank { -0.0 } else { (i as f32) * 0.03125 - 0.5 }).collect();

        for li in 0..(ce - cs) {
            let mut mq = mq_orig.clone();
            delta.apply_msg_query(li, &mut mq).unwrap();
            assert_eq!(mq.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), mq_orig.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            for port in 0..4 {
                let mut down = down_orig.clone();
                delta.apply_down(li, port, &mut down).unwrap();
                assert_eq!(down.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), down_orig.iter().map(|x| x.to_bits()).collect::<Vec<_>>());

                let mut gf = gf_orig.clone();
                delta.apply_gain_forget(li, port, &mut gf).unwrap();
                assert_eq!(gf.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), gf_orig.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn sentinel_coordinates_map_to_exact_ports_and_halves() {
        let (cs, ce, dim, rank) = (6, 8, 4, 3);
        let mut m = zero_delta_map(cs, ce, dim, rank);

        // delta_query [li=1, port=3 (mlp/ffn), d=2] and [li=0, port=1 (k), d=3]
        set_f32(&mut m, MSG_QUERY_KEY, 4 * dim + 3 * dim + 2, 11.25);
        set_f32(&mut m, MSG_QUERY_KEY, dim + 3, -7.5);

        // Layer 7 mlp (port 3) down_proj [r=2, c=dim+1=5] (msg half)
        let l7_mlp = "model.layers.7.mlp_message_gate";
        set_f32(&mut m, &format!("{l7_mlp}.down_proj.delta"), 2 * (2 * dim) + (dim + 1), 3.0);
        // Layer 7 mlp gain [n=1, r=2] (first half of gain_forget)
        set_f32(&mut m, &format!("{l7_mlp}.message_gate_proj.delta"), rank + 2, 0.75);
        // Layer 7 mlp forget [n=3, r=2] (second half of gain_forget)
        set_f32(&mut m, &format!("{l7_mlp}.forget_gate_proj.delta"), 3 * rank + 2, 1.25);

        // Layer 6 q (port 0) down_proj [r=0, c=1] (x half)
        set_f32(&mut m, "model.layers.6.q_message_gate.down_proj.delta", 1, -2.0);

        let f = write_safetensors("sentinels", m);
        let delta = C32Delta::load(&f.0, cs, ce, dim, rank).unwrap();
        assert_eq!(delta.max_abs(), 11.25);

        // Verify msg_query coordinates
        let mut mq0 = vec![1.0f32; 4 * dim];
        delta.apply_msg_query(0, &mut mq0).unwrap();
        for (idx, &v) in mq0.iter().enumerate() {
            let expected = if idx == dim + 3 { 1.0 - 7.5 } else { 1.0 };
            assert_eq!(v, expected, "mq0[{idx}]");
        }
        let mut mq1 = vec![2.0f32; 4 * dim];
        delta.apply_msg_query(1, &mut mq1).unwrap();
        for (idx, &v) in mq1.iter().enumerate() {
            let expected = if idx == 3 * dim + 2 { 2.0 + 11.25 } else { 2.0 };
            assert_eq!(v, expected, "mq1[{idx}]");
        }

        // Ports 0, 1, 2 on layer 7 must remain untouched.
        for port in 0..3 {
            let mut down = vec![0.5f32; rank * 2 * dim];
            delta.apply_down(1, port, &mut down).unwrap();
            assert!(down.iter().all(|&v| v == 0.5), "layer 7 port {port} down modified");

            let mut gf = vec![0.25f32; 2 * dim * rank];
            delta.apply_gain_forget(1, port, &mut gf).unwrap();
            assert!(gf.iter().all(|&v| v == 0.25), "layer 7 port {port} gain_forget modified");
        }

        // Layer 6 port 0 down_proj touched only at [0, 1].
        let mut l6_q_down = vec![0.0f32; rank * 2 * dim];
        delta.apply_down(0, 0, &mut l6_q_down).unwrap();
        for (idx, &v) in l6_q_down.iter().enumerate() {
            assert_eq!(v, if idx == 1 { -2.0 } else { 0.0 }, "l6_q_down[{idx}]");
        }

        // Layer 7 port 3 (ffn) verified both by index and through ref_ctrl.
        let mut l7_ffn_down = vec![0.0f32; rank * 2 * dim];
        let mut l7_ffn_gf = vec![0.0f32; 2 * dim * rank];
        delta.apply_down(1, 3, &mut l7_ffn_down).unwrap();
        delta.apply_gain_forget(1, 3, &mut l7_ffn_gf).unwrap();

        assert_eq!(l7_ffn_down[2 * (2 * dim) + dim + 1], 3.0);
        assert_eq!(l7_ffn_down.iter().filter(|&&v| v != 0.0).count(), 1);
        assert_eq!(l7_ffn_gf[rank + 2], 0.75); // gain[1, 2]
        assert_eq!(l7_ffn_gf[dim * rank + 3 * rank + 2], 1.25); // forget[3, 2]
        assert_eq!(l7_ffn_gf.iter().filter(|&&v| v != 0.0).count(), 2);

        let x = [1.0f32, 2.0, -1.0, 4.0];
        let msg = [0.5f32, 1.5, -2.0, 0.25];
        let out = ref_ctrl(&l7_ffn_down, &l7_ffn_gf, &x, &msg, dim, rank);
        let rm = 1.0f32 / (msg.iter().map(|&b| b * b).sum::<f32>() / dim as f32 + 1e-6f32).sqrt();
        let cd2 = 3.0 * msg[1] * rm;
        let expected_out = [
            x[0],                                // untouched
            x[1] + (0.75 * cd2).tanh() * msg[1], // gain[1,2] drives msg[1]
            x[2],                                // untouched
            x[3] - (1.25 * cd2).tanh() * x[3],   // forget[3,2] attenuates x[3]
        ];
        for i in 0..dim {
            assert!((out[i] - expected_out[i]).abs() < 1e-6, "out[{i}]={} expected={}", out[i], expected_out[i]);
        }
    }

    #[test]
    fn loads_bf16_and_f16_deltas() {
        let (cs, ce, dim, rank) = (0, 1, 2, 2);
        let mut m = zero_delta_map(cs, ce, dim, rank);
        // BF16 1.5 = 0x3fc0, F16 0.5 = 0x3800
        let mut bf = vec![0u16; dim * rank];
        bf[1] = 0x3fc0;
        m.insert("model.layers.0.q_message_gate.message_gate_proj.delta".into(), TensorData::Bf16(vec![dim as u64, rank as u64], bf));
        let mut f16 = vec![0u16; dim * rank];
        f16[2] = 0x3800;
        m.insert("model.layers.0.q_message_gate.forget_gate_proj.delta".into(), TensorData::F16(vec![dim as u64, rank as u64], f16));

        let f = write_safetensors("mixed-fp", m);
        let delta = C32Delta::load(&f.0, cs, ce, dim, rank).unwrap();
        let mut gf = vec![0.25f32; 2 * dim * rank];
        delta.apply_gain_forget(0, 0, &mut gf).unwrap();
        assert_eq!(gf[1], 1.75);
        assert_eq!(gf[dim * rank + 2], 0.75);
    }

    #[test]
    fn rejects_missing_extra_wrong_shape_dtype_and_non_finite() {
        let (cs, ce, dim, rank) = (6, 7, 4, 2);

        // Invalid range / dims
        let ok = write_safetensors("range", zero_delta_map(cs, ce, dim, rank));
        assert!(C32Delta::load(&ok.0, 6, 6, dim, rank).is_err());
        assert!(C32Delta::load(&ok.0, 7, 6, dim, rank).is_err());
        assert!(C32Delta::load(&ok.0, cs, ce, 0, rank).is_err());
        assert!(C32Delta::load(&ok.0, cs, ce, dim, 0).is_err());

        // Missing delta_query
        let mut m = zero_delta_map(cs, ce, dim, rank);
        m.remove(MSG_QUERY_KEY);
        let f = write_safetensors("missing-mq", m);
        assert!(C32Delta::load(&f.0, cs, ce, dim, rank).unwrap_err().to_string().contains("missing tensor"));

        // Missing gate key
        let mut m = zero_delta_map(cs, ce, dim, rank);
        m.remove("model.layers.6.mlp_message_gate.forget_gate_proj.delta");
        let f = write_safetensors("missing-gate", m);
        assert!(C32Delta::load(&f.0, cs, ce, dim, rank).unwrap_err().to_string().contains("missing tensor"));

        // Extra unknown key
        let mut m = zero_delta_map(cs, ce, dim, rank);
        m.insert("model.layers.6.extra.delta".into(), TensorData::F32(vec![1], vec![0.0]));
        let f = write_safetensors("extra", m);
        assert!(C32Delta::load(&f.0, cs, ce, dim, rank).unwrap_err().to_string().contains("unexpected extra tensor"));

        // Transposed down_proj [2 * dim, rank] instead of [rank, 2 * dim]
        let mut m = zero_delta_map(cs, ce, dim, rank);
        m.insert("model.layers.6.q_message_gate.down_proj.delta".into(), TensorData::F32(vec![(2 * dim) as u64, rank as u64], vec![0.0; 2 * dim * rank]));
        let f = write_safetensors("shape-down", m);
        assert!(C32Delta::load(&f.0, cs, ce, dim, rank).unwrap_err().to_string().contains("shape"));

        // Transposed message_gate_proj [rank, dim] instead of [dim, rank]
        let mut m = zero_delta_map(cs, ce, dim, rank);
        m.insert("model.layers.6.k_message_gate.message_gate_proj.delta".into(), TensorData::F32(vec![rank as u64, dim as u64], vec![0.0; dim * rank]));
        let f = write_safetensors("shape-gain", m);
        assert!(C32Delta::load(&f.0, cs, ce, dim, rank).unwrap_err().to_string().contains("shape"));

        // Wrong n_core in delta_query
        let mut m = zero_delta_map(cs, ce, dim, rank);
        m.insert(MSG_QUERY_KEY.into(), TensorData::F32(vec![2, 4, dim as u64], vec![0.0; 2 * 4 * dim]));
        let f = write_safetensors("shape-mq", m);
        assert!(C32Delta::load(&f.0, cs, ce, dim, rank).unwrap_err().to_string().contains("shape"));

        // Unsupported dtype
        let mut m = zero_delta_map(cs, ce, dim, rank);
        m.insert("model.layers.6.v_message_gate.down_proj.delta".into(), TensorData::I32(vec![rank as u64, (2 * dim) as u64], vec![0; rank * 2 * dim]));
        let f = write_safetensors("dtype", m);
        assert!(C32Delta::load(&f.0, cs, ce, dim, rank).unwrap_err().to_string().contains("unsupported dtype"));

        // NaN delta
        let mut m = zero_delta_map(cs, ce, dim, rank);
        set_f32(&mut m, "model.layers.6.q_message_gate.down_proj.delta", 0, f32::NAN);
        let f = write_safetensors("nan-delta", m);
        assert!(C32Delta::load(&f.0, cs, ce, dim, rank).unwrap_err().to_string().contains("non-finite"));

        // Inf delta
        let mut m = zero_delta_map(cs, ce, dim, rank);
        set_f32(&mut m, "model.layers.6.mlp_message_gate.forget_gate_proj.delta", 1, f32::INFINITY);
        let f = write_safetensors("inf-delta", m);
        assert!(C32Delta::load(&f.0, cs, ce, dim, rank).unwrap_err().to_string().contains("non-finite"));

        // Non-finite base and overflow sum on apply
        let valid = C32Delta::load(&ok.0, cs, ce, dim, rank).unwrap();
        let mut bad_base = vec![0.0f32; 4 * dim];
        bad_base[2] = f32::NAN;
        assert!(valid.apply_msg_query(0, &mut bad_base).unwrap_err().to_string().contains("non-finite base"));

        let mut inf_base = vec![0.0f32; 4 * dim];
        inf_base[0] = f32::NEG_INFINITY;
        assert!(valid.apply_msg_query(0, &mut inf_base).unwrap_err().to_string().contains("non-finite base"));

        let mut ov_map = zero_delta_map(cs, ce, dim, rank);
        set_f32(&mut ov_map, MSG_QUERY_KEY, 0, f32::MAX);
        let f_ov = write_safetensors("overflow-sum", ov_map);
        let ov_delta = C32Delta::load(&f_ov.0, cs, ce, dim, rank).unwrap();
        let mut max_base = vec![0.0f32; 4 * dim];
        max_base[0] = f32::MAX;
        assert!(ov_delta.apply_msg_query(0, &mut max_base).unwrap_err().to_string().contains("non-finite sum"));

        // Mismatched base length
        let mut short = vec![0.0f32; 4 * dim - 1];
        assert!(valid.apply_msg_query(0, &mut short).is_err());
        let mut short_gf = vec![0.0f32; 2 * dim * rank - 1];
        assert!(valid.apply_gain_forget(0, 0, &mut short_gf).is_err());
    }

    #[test]
    fn loads_real_sample_when_env_provided() {
        let Some(path) = astral_core::settings::var_os("ASTRAL_C32_DELTA").filter(|v| !v.is_empty()) else {
            return;
        };
        let delta = C32Delta::load(Path::new(&path), 6, 18, 2304, 64).unwrap();
        assert_eq!(delta.key_count(), 145);
        assert!(delta.max_abs() > 0.0 && delta.max_abs() < 1.0, "unexpected max_abs={}", delta.max_abs());
    }
}
