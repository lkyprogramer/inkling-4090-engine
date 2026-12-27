// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Inkling 2 Mini from its native safetensors checkpoint.
//!
//! The checkpoint is presented as a [`Gguf`] with the tensor names, types and layouts of the
//! GGUF conversion, so the model loads through the same code path and gets the same kernels:
//!
//! - dense projections and the embeddings (BF16) are quantised to Q8_0 exactly as ggml does;
//! - NVFP4 experts are repacked into GGUF NVFP4 blocks without requantisation, with the
//!   per-expert global scale `amax / outer_scale_denominator`;
//! - MXFP8 experts are dequantised and quantised to Q8_0;
//! - the fused gate/up expert rows, stored interleaved (gate, up, gate, ...), are split into a
//!   gate half followed by an up half;
//! - norms, short-convolution taps, routing and loop-controller weights become F32, with the
//!   transposes and the time reversal (dynamic short-conv static taps) the graph expects.
//!
//! Each tensor is converted when it is read; nothing is written to disk.

use crate::safetensors::{validate_shard_filename, Safetensors, StTensor};
use crate::{Gguf, TensorInfo, Value};
use astral_core::{AstralError, Result};
use astral_quant::GgmlType;
use serde_json::Value as Json;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("inkling checkpoint: {}", astral_core::printable_error(&m)))
}

fn non_finite_error(name: &str, index: usize, width: Option<u64>) -> AstralError {
    match width.and_then(|w| usize::try_from(w).ok()).filter(|&w| w > 0) {
        Some(w) => bad(format!("{name}: non-finite input at row {}, column {}", index / w, index % w)),
        None => bad(format!("{name}: non-finite input at element {index}")),
    }
}

/// Layout change applied to an F32 tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Xf {
    /// Same element order; GGML dims are the safetensors shape reversed.
    Id,
    /// `[a, b]` -> GGML `[a, b]`: element `(i, j)` lands at `j * a + i`.
    Transpose,
    /// Transpose with the first axis reversed (static short-conv taps).
    FlipTranspose,
}

#[derive(Clone, Debug)]
enum Recipe {
    F32(String, Xf),
    Bf16(String),
    Q8(String),
    /// Loop message queries of core layer `i`.
    MsgQuery(usize),
    /// Per-expert NVFP4 global scale: `<base>_amax / <base>_outer_scale_denominator`.
    ExpertScale(String),
    /// Expert weights `<base>` (+ `<base>_scale`); `true` splits interleaved gate/up rows.
    Nvfp4(String, bool),
    Mxfp8ToQ8(String, bool),
}

struct Source {
    shards: Vec<Safetensors>,
    index: HashMap<String, usize>,
}

impl Source {
    fn open(dir: &Path) -> Result<Self> {
        let mut files: Vec<PathBuf> = Vec::new();
        let idx = dir.join("model.safetensors.index.json");
        if idx.exists() {
            let j: Json = serde_json::from_slice(&crate::safetensors::read_index(&idx)?).map_err(|e| bad(format!("{}: {e}", idx.display())))?;
            let map = j["weight_map"].as_object().ok_or_else(|| bad("index has no weight_map".into()))?;
            for (tensor_name, value) in map {
                let f = value.as_str().ok_or_else(|| bad(format!("{tensor_name}: shard is not a string")))?;
                if !validate_shard_filename(f) {
                    return Err(bad(format!("{tensor_name}: shard {f:?} is not a plain file name")));
                }
                let p = dir.join(f);
                if !files.contains(&p) {
                    files.push(p);
                }
            }
        } else {
            for e in std::fs::read_dir(dir)? {
                let p = e?.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                if name.ends_with(".safetensors") && name != "mtp.safetensors" {
                    files.push(p);
                }
            }
            files.sort();
        }
        if files.is_empty() {
            return Err(bad(format!("no model safetensors in {}", dir.display())));
        }
        let mut shards = Vec::with_capacity(files.len());
        let mut index = HashMap::new();
        for (i, f) in files.iter().enumerate() {
            let st = Safetensors::open(f)?;
            for n in st.names() {
                index.insert(n.to_string(), i);
            }
            shards.push(st);
        }
        Ok(Self { shards, index })
    }

    fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn get(&self, name: &str) -> Result<(&Safetensors, &StTensor)> {
        let &i = self.index.get(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
        let st = &self.shards[i];
        Ok((st, st.tensor(name).expect("indexed")))
    }

    fn shape(&self, name: &str) -> Result<Vec<u64>> {
        Ok(self.get(name)?.1.shape.clone())
    }

    fn dtype(&self, name: &str) -> Result<String> {
        Ok(self.get(name)?.1.dtype.clone())
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (st, t) = self.get(name)?;
        let values = st.read_f32(t)?;
        if let Some(i) = values.iter().position(|x| !x.is_finite()) {
            return Err(non_finite_error(name, i, t.shape.last().copied()));
        }
        Ok(values)
    }

    fn raw(&self, name: &str) -> Result<Vec<u8>> {
        let (st, t) = self.get(name)?;
        st.read(t)
    }
}

/// Shape without size-1 axes (at least one axis kept).
fn squeeze(s: &[u64]) -> Vec<u64> {
    let v: Vec<u64> = s.iter().copied().filter(|&d| d != 1).collect();
    if v.is_empty() {
        vec![1]
    } else {
        v
    }
}

fn reversed(s: &[u64]) -> Vec<u64> {
    let mut v = squeeze(s);
    v.reverse();
    v
}

/// The text model's configuration as GGUF metadata.
fn metadata(cfg: &Json, name: &str) -> Result<Vec<(String, Value)>> {
    let t = &cfg["text_config"];
    let u = |k: &str| t[k].as_u64().map(|v| v as u32).ok_or_else(|| bad(format!("config: missing {k}")));
    let f = |k: &str| t[k].as_f64().map(|v| v as f32).ok_or_else(|| bad(format!("config: missing {k}")));
    let lc = &t["loop_config"];
    let lu = |k: &str| lc[k].as_u64().map(|v| v as u32).ok_or_else(|| bad(format!("config: missing loop_config.{k}")));
    let n_layer = u("num_hidden_layers")?;
    let local: Vec<u64> = t["local_layer_ids"].as_array().ok_or_else(|| bad("config: missing local_layer_ids".into()))?.iter().filter_map(|v| v.as_u64()).collect();
    if t["sliding_window_size"].as_u64() != t["rel_extent"].as_u64() {
        return Err(bad("sliding window differs from the relative extent".into()));
    }
    let a = "inkling2_loop";
    let mut m: Vec<(String, Value)> = vec![("general.architecture".into(), Value::Str(a.into())), ("general.name".into(), Value::Str(name.into())), ("general.alignment".into(), Value::U32(32))];
    let mut put = |k: &str, v: Value| m.push((format!("{a}.{k}"), v));
    put("block_count", Value::U32(n_layer));
    put("context_length", Value::U32(u("model_max_length")?));
    put("embedding_length", Value::U32(u("hidden_size")?));
    put("feed_forward_length", Value::U32(u("intermediate_size")?));
    put("attention.head_count", Value::U32(u("num_attention_heads")?));
    put("attention.head_count_kv", Value::U32(u("num_key_value_heads")?));
    put("attention.layer_norm_rms_epsilon", Value::F32(f("rms_norm_eps")?));
    put("attention.key_length", Value::U32(u("head_dim")?));
    put("attention.value_length", Value::U32(u("head_dim")?));
    put("expert_count", Value::U32(u("n_routed_experts")?));
    put("expert_used_count", Value::U32(u("num_experts_per_tok")?));
    put("expert_feed_forward_length", Value::U32(u("intermediate_size")?));
    put("expert_weights_scale", Value::F32(f("route_scale")?));
    put("loop.count", Value::U32(lu("num_passes")?));
    put("loop.start", Value::U32(lu("core_start")?));
    put("loop.end", Value::U32(lu("core_end")?));
    put("loop.gate_rank", Value::U32(lu("gate_rank")?));
    put("loop.varying", Value::Bool(lc["is_varloop"].as_bool().unwrap_or(false)));
    put("vocab_size", Value::U32(u("vocab_size")?));
    put("vocab_size_unpadded", Value::U32(u("unpadded_vocab_size")?));
    put("attention.sliding_window", Value::U32(u("sliding_window_size")?));
    put("attention.sliding_window_pattern", Value::Array((0..n_layer as u64).map(|l| Value::Bool(local.contains(&l))).collect()));
    put("attention.relative_length", Value::U32(u("d_rel")?));
    put("attention.relative_extent", Value::U32(u("rel_extent")?));
    put("attention.qk_clip", Value::F32(f("qk_l2_clip_threshold")?));
    put("attention.relative_clip", Value::F32(f("rel_l2_clip_threshold")?));
    put("attention.log_scale_floor", Value::F32(f("log_scaling_n_floor")?));
    put("attention.log_scale_alpha", Value::F32(f("log_scaling_alpha")?));
    put("activation.situ_beta", Value::F32(f("mlp_gate_softcap")?));
    put("activation.situ_linear_beta", Value::F32(f("mlp_up_softcap")?));
    put("attn_res.block_size", Value::U32(u("n_layers_per_attn_res_block")?));
    put("final_logit_softcapping", Value::F32(f("final_logit_softcapping")?));
    put("shortconv.l_cache", Value::U32(u("sconv_kernel_size")?));
    Ok(m)
}

type Plan = Vec<(String, Vec<u64>, GgmlType, Recipe)>;

/// The GGUF tensor table and how to build each tensor.
fn plan(src: &Source, cfg: &Json) -> Result<Plan> {
    let t = &cfg["text_config"];
    let n_layer = t["num_hidden_layers"].as_u64().unwrap_or(0) as usize;
    let lc = &t["loop_config"];
    let (core_start, core_end) = (lc["core_start"].as_u64().unwrap_or(0) as usize, lc["core_end"].as_u64().unwrap_or(0) as usize);
    let mut p: Plan = Vec::new();
    let f32_id = |p: &mut Plan, gg: String, st: String| -> Result<()> {
        let dims = reversed(&src.shape(&st)?);
        p.push((gg, dims, GgmlType::F32, Recipe::F32(st, Xf::Id)));
        Ok(())
    };
    let q8 = |p: &mut Plan, gg: String, st: String| -> Result<()> {
        let dims = reversed(&src.shape(&st)?);
        p.push((gg, dims, GgmlType::Q8_0, Recipe::Q8(st)));
        Ok(())
    };
    let m = "model.llm.";
    q8(&mut p, "token_embd.weight".into(), format!("{m}embed.weight"))?;
    f32_id(&mut p, "token_embd_norm.weight".into(), format!("{m}embed_norm.weight"))?;
    q8(&mut p, "output.weight".into(), format!("{m}unembed.weight"))?;
    f32_id(&mut p, "output_norm.weight".into(), format!("{m}norm.weight"))?;
    f32_id(&mut p, "output_res_query.weight".into(), format!("{m}attn_res.output_query"))?;

    for l in 0..n_layer {
        let s = |x: &str| format!("{m}layers.{l}.{x}");
        let g = |x: &str| format!("blk.{l}.{x}");
        for (gg, st) in [
            ("attn_norm.weight", "attn_norm.weight"),
            ("attn_q_inp_norm.weight", "q_input_norm.weight"),
            ("attn_k_inp_norm.weight", "k_input_norm.weight"),
            ("attn_v_inp_norm.weight", "v_input_norm.weight"),
            ("ffn_norm.weight", "mlp_norm.weight"),
        ] {
            if src.has(&s(st)) {
                f32_id(&mut p, g(gg), s(st))?;
            }
        }
        for (gg, st) in [
            ("attn_q.weight", "attn.wq_du.weight"),
            ("attn_k.weight", "attn.wk_dv.weight"),
            ("attn_v.weight", "attn.wv_dv.weight"),
            ("attn_output.weight", "attn.wo_ud.weight"),
            ("attn_gate.weight", "attn.gate_attn.weight"),
            ("attn_rel.weight", "attn.wr_du.weight"),
        ] {
            q8(&mut p, g(gg), s(st))?;
        }
        f32_id(&mut p, g("attn_q_clip.weight"), s("attn.q_l2_clip.scale"))?;
        f32_id(&mut p, g("attn_rel_clip.weight"), s("attn.rel_l2_clip.scale"))?;
        let rel = s("attn.rel_logits_proj.proj");
        let rs = squeeze(&src.shape(&rel)?);
        p.push((g("attn_rel_bias.weight"), rs.clone(), GgmlType::F32, Recipe::F32(rel, Xf::Transpose)));
        let sink = s("attn.attn_sink_proj.weight");
        p.push((g("attn_sink_proj.weight"), reversed(&src.shape(&sink)?), GgmlType::Bf16, Recipe::Bf16(sink)));
        for kv in ["k", "v"] {
            let plain = s(&format!("attn.{kv}_sconv.weight"));
            if src.has(&plain) {
                f32_id(&mut p, g(&format!("attn_{kv}_conv.weight")), plain)?;
            } else {
                let st = s(&format!("attn.{kv}_sconv.static_w"));
                let dims = squeeze(&src.shape(&st)?);
                p.push((g(&format!("attn_{kv}_conv.weight")), dims, GgmlType::F32, Recipe::F32(st, Xf::FlipTranspose)));
                let proj = s(&format!("attn.{kv}_sconv.weight_proj"));
                p.push((g(&format!("attn_{kv}_conv_proj.weight")), reversed(&src.shape(&proj)?), GgmlType::Bf16, Recipe::Bf16(proj)));
            }
        }
        f32_id(&mut p, g("attn_post_conv.weight"), s("attn_sconv.weight"))?;
        f32_id(&mut p, g("ffn_post_conv.weight"), s("mlp_sconv.weight"))?;
        f32_id(&mut p, g("ffn_gate_inp.weight"), s("mlp.gate.weight"))?;
        f32_id(&mut p, g("exp_probs_b.bias"), s("mlp.gate.bias"))?;
        if l >= 1 {
            f32_id(&mut p, g("attn_res_query.weight"), format!("{m}attn_res.attn_queries.{}", l - 1))?;
        }
        f32_id(&mut p, g("ffn_res_query.weight"), format!("{m}attn_res.mlp_queries.{l}"))?;

        for (gg, st, split) in [("ffn_gate_up_exps", "mlp.experts.w13_weight", true), ("ffn_down_exps", "mlp.experts.w2_weight", false)] {
            let base = s(st);
            let shape = src.shape(&base)?;
            let [e, n, kb] = shape[..] else { return Err(bad(format!("{base}: shape {shape:?}"))) };
            if split && !n.is_multiple_of(2) {
                return Err(bad(format!("{base}: split expert rows {n} must be even")));
            }
            match src.dtype(&base)?.as_str() {
                "U8" => {
                    let k = kb.checked_mul(2).ok_or_else(|| bad(format!("{base}: expert width {kb} overflows")))?;
                    p.push((g(&format!("{gg}.weight")), vec![k, n, e], GgmlType::Nvfp4, Recipe::Nvfp4(base.clone(), split)));
                    p.push((g(&format!("{gg}.scale")), vec![e], GgmlType::F32, Recipe::ExpertScale(base)));
                }
                "F8_E4M3" => p.push((g(&format!("{gg}.weight")), vec![kb, n, e], GgmlType::Q8_0, Recipe::Mxfp8ToQ8(base, split))),
                d => return Err(bad(format!("{base}: expert dtype {d} not supported"))),
            }
        }

        if (core_start..core_end).contains(&l) {
            for (gg, st) in [("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")] {
                for w in ["down", "forget", "gain"] {
                    f32_id(&mut p, g(&format!("loop_{gg}_ctrl_{w}.weight")), s(&format!("controllers.{st}.{w}_weight")))?;
                }
            }
            let dim = t["hidden_size"].as_u64().unwrap_or(0);
            p.push((g("loop_msg_query.weight"), vec![dim, 4], GgmlType::F32, Recipe::MsgQuery(l - core_start)));
        }
    }
    Ok(p)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// FP8 E4M3 (fn): bias 7, no infinities, `0x7f` / `0xff` are NaN.
fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((b >> 3) & 0xf, (b & 7) as f32);
    if b & 0x7f == 0x7f {
        return f32::NAN;
    }
    sign * if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e as i32 - 7) }
}

/// UE8M0 block scale `2^(s - 127)`.
fn e8m0(s: u8) -> f32 {
    match s {
        0 => f32::from_bits(1 << 22),
        255 => f32::NAN,
        s => f32::from_bits((s as u32) << 23),
    }
}

/// Partition whole rows across workers, passing each its first row and output range.
fn par_row_ranges(out: &mut [u8], row_bytes: usize, f: impl Fn(usize, &mut [u8]) -> Result<()> + Sync) -> Result<()> {
    if row_bytes == 0 || !out.len().is_multiple_of(row_bytes) {
        return Err(bad(format!("invalid conversion row size {row_bytes} for {} output bytes", out.len())));
    }
    let rows = out.len() / row_bytes;
    if rows == 0 {
        return Ok(());
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rows);
    let per = rows.div_ceil(threads);
    std::thread::scope(|sc| {
        let jobs: Vec<_> = out
            .chunks_mut(per * row_bytes)
            .enumerate()
            .map(|(t, chunk)| {
                let f = &f;
                sc.spawn(move || f(t * per, chunk))
            })
            .collect();
        jobs.into_iter().try_for_each(|j| j.join().map_err(|_| bad("conversion thread panicked".into()))?)
    })
}

fn par_rows(out: &mut [u8], row_bytes: usize, f: impl Fn(usize, &mut [u8]) -> Result<()> + Sync) -> Result<()> {
    par_row_ranges(out, row_bytes, |first, chunk| {
        for (i, dst) in chunk.chunks_mut(row_bytes).enumerate() {
            f(first + i, dst)?;
        }
        Ok(())
    })
}

const BF16_CHUNK_BYTES: usize = 1 << 20;

/// Read BF16 rows into bounded, reusable worker buffers and encode into the final Q8_0 bytes.
fn bf16_to_q8(st: &Safetensors, t: &StTensor, k: usize, out: &mut [u8], chunk_bytes: usize) -> Result<()> {
    if k == 0 || !k.is_multiple_of(32) {
        return Err(bad(format!("{}: invalid Q8 row width {k}", t.name)));
    }
    let src_row_bytes = k.checked_mul(2).ok_or_else(|| bad(format!("{}: BF16 row size overflows for width {k}", t.name)))?;
    let dst_row_bytes = (k / 32).checked_mul(34).ok_or_else(|| bad(format!("{}: Q8 row size overflows for width {k}", t.name)))?;
    if !out.len().is_multiple_of(dst_row_bytes) {
        return Err(bad(format!("{}: invalid Q8 output length {} for row size {dst_row_bytes}", t.name, out.len())));
    }
    let total_rows = out.len() / dst_row_bytes;
    let expected_src_bytes = u64::try_from(total_rows).ok().and_then(|r| u64::try_from(src_row_bytes).ok().and_then(|b| r.checked_mul(b)));
    if expected_src_bytes != Some(t.len) {
        return Err(bad(format!("{}: BF16 source length {} does not match {total_rows} x {k}", t.name, t.len)));
    }
    par_row_ranges(out, dst_row_bytes, |first, dst| {
        let rows = (chunk_bytes / src_row_bytes).clamp(1, dst.len() / dst_row_bytes);
        let raw_len = rows.checked_mul(src_row_bytes).ok_or_else(|| bad(format!("{}: BF16 chunk buffer size overflows", t.name)))?;
        let chunk_dst_bytes = rows.checked_mul(dst_row_bytes).ok_or_else(|| bad(format!("{}: Q8 chunk size overflows", t.name)))?;
        let mut raw = vec![0; raw_len];
        let mut values = vec![0.0; k];
        for (chunk, q) in dst.chunks_mut(chunk_dst_bytes).enumerate() {
            let first = first.checked_add(chunk.checked_mul(rows).ok_or_else(|| bad(format!("{}: row index overflows", t.name)))?).ok_or_else(|| bad(format!("{}: row index overflows", t.name)))?;
            let q_rows = q.len() / dst_row_bytes;
            let input_len = q_rows.checked_mul(src_row_bytes).ok_or_else(|| bad(format!("{}: BF16 input slice length overflows", t.name)))?;
            let input = &mut raw[..input_len];
            let byte_offset =
                u64::try_from(first).ok().and_then(|f| u64::try_from(src_row_bytes).ok().and_then(|b| f.checked_mul(b))).ok_or_else(|| bad(format!("{}: BF16 byte offset overflows", t.name)))?;
            st.read_range_into(t, byte_offset, input)?;
            for (i, (b, qrow)) in input.chunks_exact(src_row_bytes).zip(q.chunks_exact_mut(dst_row_bytes)).enumerate() {
                for (v, b) in values.iter_mut().zip(b.as_chunks::<2>().0) {
                    *v = astral_quant::bf16_to_f32(u16::from_le_bytes(*b));
                }
                astral_quant::quantize_q8_0_into(&values, qrow).map_err(|e| bad(format!("{}: row {}: {e}", t.name, first + i)))?;
            }
        }
        Ok(())
    })
}

/// Source row for GGUF row `r` of `n`: interleaved gate/up rows become gate half, up half.
fn src_row(r: usize, n: usize, split: bool) -> usize {
    if !split {
        r
    } else if r < n / 2 {
        2 * r
    } else {
        2 * (r - n / 2) + 1
    }
}

fn transpose_f32(name: &str, v: &[f32], shape: &[u64], flip: bool) -> Result<Vec<f32>> {
    let s = squeeze(shape);
    let [a, b] = s[..] else { return Err(bad(format!("{name}: cannot transpose shape {s:?}"))) };
    let a = usize::try_from(a).map_err(|_| bad(format!("{name}: transpose dimension {a} overflows")))?;
    let b = usize::try_from(b).map_err(|_| bad(format!("{name}: transpose dimension {b} overflows")))?;
    let total = a.checked_mul(b).ok_or_else(|| bad(format!("{name}: transpose shape {s:?} overflows")))?;
    if v.len() != total {
        return Err(bad(format!("{name}: transpose shape {s:?} expects {total} elements, got {}", v.len())));
    }
    let mut out = vec![0f32; total];
    for i in 0..a {
        let si = if flip { a - 1 - i } else { i };
        for j in 0..b {
            out[j * a + i] = v[si * b + j];
        }
    }
    Ok(out)
}

fn build(src: &Source, recipe: &Recipe, info: &TensorInfo, dim: usize) -> Result<Vec<u8>> {
    Ok(match recipe {
        Recipe::F32(name, xf) => {
            let v = src.f32(name)?;
            match xf {
                Xf::Id => f32_bytes(&v),
                Xf::Transpose | Xf::FlipTranspose => {
                    let out = transpose_f32(name, &v, &src.shape(name)?, *xf == Xf::FlipTranspose)?;
                    f32_bytes(&out)
                }
            }
        }
        Recipe::Bf16(name) => {
            if src.dtype(name)? != "BF16" {
                return Err(bad(format!("{name}: expected BF16")));
            }
            let raw = src.raw(name)?;
            if let Some(i) = raw.as_chunks::<2>().0.iter().position(|b| !astral_quant::bf16_to_f32(u16::from_le_bytes(*b)).is_finite()) {
                return Err(non_finite_error(name, i, info.dims.first().copied()));
            }
            raw
        }
        Recipe::Q8(name) => {
            let Some(&k) = info.dims.first() else {
                return Err(bad(format!("{name}: empty Q8 dimensions")));
            };
            let k = usize::try_from(k).map_err(|_| bad(format!("{name}: Q8 row width {k} overflows")))?;
            if k == 0 || !k.is_multiple_of(32) {
                return Err(bad(format!("{name}: invalid Q8 row width {k}")));
            }
            let n_bytes = usize::try_from(info.n_bytes).map_err(|_| bad(format!("{name}: Q8 byte length {} overflows", info.n_bytes)))?;
            let dst_row_bytes = (k / 32).checked_mul(34).ok_or_else(|| bad(format!("{name}: Q8 row size overflows for width {k}")))?;
            let rows = info.dims[1..]
                .iter()
                .try_fold(1usize, |acc, &d| usize::try_from(d).ok().and_then(|d| acc.checked_mul(d)))
                .ok_or_else(|| bad(format!("{name}: Q8 dimensions {:?} overflow", info.dims)))?;
            let expected_bytes = rows.checked_mul(dst_row_bytes).ok_or_else(|| bad(format!("{name}: Q8 byte length overflows")))?;
            if n_bytes != expected_bytes {
                return Err(bad(format!("{name}: Q8 byte length {n_bytes} does not match dims {:?} (expected {expected_bytes})", info.dims)));
            }
            let (st, t) = src.get(name)?;
            if t.dtype == "BF16" {
                let src_row_bytes = k.checked_mul(2).ok_or_else(|| bad(format!("{name}: BF16 row size overflows for width {k}")))?;
                let expected_src_bytes = u64::try_from(rows).ok().and_then(|r| u64::try_from(src_row_bytes).ok().and_then(|b| r.checked_mul(b)));
                if expected_src_bytes != Some(t.len) {
                    return Err(bad(format!("{name}: BF16 source length {} does not match {rows} x {k}", t.len)));
                }
                let mut out = vec![0u8; n_bytes];
                bf16_to_q8(st, t, k, &mut out, BF16_CHUNK_BYTES)?;
                out
            } else {
                let expected_elems = rows.checked_mul(k).ok_or_else(|| bad(format!("{name}: Q8 element count overflows")))?;
                if t.n_elements() != u64::try_from(expected_elems).ok() {
                    return Err(bad(format!("{name}: source element count {:?} does not match {expected_elems}", t.n_elements())));
                }
                let v = st.read_f32(t)?;
                if v.len() != expected_elems {
                    return Err(bad(format!("{name}: decoded {} elements, expected {expected_elems}", v.len())));
                }
                let mut out = vec![0u8; n_bytes];
                par_rows(&mut out, dst_row_bytes, |r, dst| astral_quant::quantize_q8_0_into(&v[r * k..(r + 1) * k], dst).map_err(|e| bad(format!("{name}: row {r}: {e}"))))?;
                out
            }
        }
        Recipe::MsgQuery(i) => {
            if dim == 0 {
                return Err(bad("cross-pass queries: hidden_size is 0".into()));
            }
            let [d0, d1] = info.dims[..] else {
                return Err(bad(format!("{}: expected 2D MsgQuery dims, got {:?}", info.name, info.dims)));
            };
            let d0 = usize::try_from(d0).map_err(|_| bad(format!("{}: MsgQuery dim {d0} overflows", info.name)))?;
            if d0 != dim || d1 != 4 {
                return Err(bad(format!("{}: MsgQuery dims {:?} do not match [{dim}, 4]", info.name, info.dims)));
            }
            let r0 = i.checked_mul(2).ok_or_else(|| bad(format!("cross-pass queries: row index {i} overflows")))?;
            let r1 = r0.checked_add(1).ok_or_else(|| bad(format!("cross-pass queries: row index {i} overflows")))?;
            let cap = dim.checked_mul(4).ok_or_else(|| bad(format!("cross-pass queries: output size for dim {dim} overflows")))?;
            let q = src.f32("model.llm.middle_cycle_cross_pass_queries")?;
            let kv = src.f32("model.llm.middle_cycle_cross_pass_kv_queries")?;
            fn row(v: &[f32], r: usize, dim: usize) -> Result<&[f32]> {
                let start = r.checked_mul(dim).ok_or_else(|| bad(format!("cross-pass queries: row {r} offset overflows")))?;
                let end = start.checked_add(dim).ok_or_else(|| bad(format!("cross-pass queries: row {r} end overflows")))?;
                v.get(start..end).ok_or_else(|| bad(format!("cross-pass queries: no row {r}")))
            }
            let parts = [row(&q, r0, dim)?, row(&kv, r0, dim)?, row(&kv, r1, dim)?, row(&q, r1, dim)?];
            let mut out = Vec::with_capacity(cap);
            for part in parts {
                out.extend_from_slice(part);
            }
            f32_bytes(&out)
        }
        Recipe::ExpertScale(base) => {
            let name = format!("{base}_amax");
            let (st, t) = src.get(&name)?;
            let mut amax = st.read_f32(t)?;
            let den = src.f32(&format!("{base}_outer_scale_denominator"))?;
            let d = *den.first().ok_or_else(|| bad(format!("{base}: empty outer scale denominator")))?;
            for (expert, a) in amax.iter_mut().enumerate() {
                *a /= d;
                if !a.is_finite() {
                    return Err(bad(format!("{base}: non-finite outer scale for expert {expert} row 0")));
                }
            }
            f32_bytes(&amax)
        }
        Recipe::Nvfp4(base, split) => {
            let [k, n, e] = info.dims[..] else {
                return Err(bad(format!("{base}: expected 3D NVFP4 dims, got {:?}", info.dims)));
            };
            let k = usize::try_from(k).map_err(|_| bad(format!("{base}: NVFP4 dimension {k} overflows")))?;
            let n = usize::try_from(n).map_err(|_| bad(format!("{base}: NVFP4 dimension {n} overflows")))?;
            let e = usize::try_from(e).map_err(|_| bad(format!("{base}: NVFP4 dimension {e} overflows")))?;
            if k == 0 || !k.is_multiple_of(64) {
                return Err(bad(format!("{base}: NVFP4 width {k} must be a positive multiple of 64")));
            }
            if *split && !n.is_multiple_of(2) {
                return Err(bad(format!("{base}: NVFP4 split row count {n} must be even")));
            }
            let rows = e.checked_mul(n).ok_or_else(|| bad(format!("{base}: NVFP4 dimensions ({k}, {n}, {e}) overflow")))?;
            let nb = k / 64;
            let w_row_bytes = k / 2;
            let sc_row_bytes = k / 16;
            let out_row_bytes = nb.checked_mul(36).ok_or_else(|| bad(format!("{base}: NVFP4 row size overflows")))?;
            let expected_w = rows.checked_mul(w_row_bytes).ok_or_else(|| bad(format!("{base}: NVFP4 weight size overflows")))?;
            let expected_sc = rows.checked_mul(sc_row_bytes).ok_or_else(|| bad(format!("{base}: NVFP4 scale size overflows")))?;
            let expected_out = rows.checked_mul(out_row_bytes).ok_or_else(|| bad(format!("{base}: NVFP4 output size overflows")))?;
            let w = src.raw(base)?;
            let sc = src.raw(&format!("{base}_scale"))?;
            if w.len() != expected_w || sc.len() != expected_sc {
                return Err(bad(format!("{base}: unexpected NVFP4 sizes")));
            }
            let mut out = vec![0u8; expected_out];
            par_rows(&mut out, out_row_bytes, |row, dst| {
                let (ex, r) = (row / n, row % n);
                let sr = ex * n + src_row(r, n, *split);
                let qs = &w[sr * w_row_bytes..(sr + 1) * w_row_bytes];
                let ds = &sc[sr * sc_row_bytes..(sr + 1) * sc_row_bytes];
                if let Some(block) = ds.iter().position(|&b| b & 0x7f == 0x7f) {
                    return Err(bad(format!("{base}: non-finite NVFP4 scale for expert {ex} row {r} (source row {}), block {block}", sr % n)));
                }
                let mut vals = vec![0u8; k];
                for (j, &b) in qs.iter().enumerate() {
                    vals[2 * j] = b & 0xf;
                    vals[2 * j + 1] = b >> 4;
                }
                for b in 0..nb {
                    let blk = &mut dst[b * 36..(b + 1) * 36];
                    blk[..4].copy_from_slice(&ds[b * 4..b * 4 + 4]);
                    for s in 0..4 {
                        let v = &vals[b * 64 + s * 16..b * 64 + s * 16 + 16];
                        for j in 0..8 {
                            blk[4 + s * 8 + j] = v[j] | (v[j + 8] << 4);
                        }
                    }
                }
                Ok(())
            })?;
            out
        }
        Recipe::Mxfp8ToQ8(base, split) => {
            let [k, n, e] = info.dims[..] else {
                return Err(bad(format!("{base}: expected 3D MXFP8 dims, got {:?}", info.dims)));
            };
            let k = usize::try_from(k).map_err(|_| bad(format!("{base}: MXFP8 dimension {k} overflows")))?;
            let n = usize::try_from(n).map_err(|_| bad(format!("{base}: MXFP8 dimension {n} overflows")))?;
            let e = usize::try_from(e).map_err(|_| bad(format!("{base}: MXFP8 dimension {e} overflows")))?;
            if k == 0 || !k.is_multiple_of(32) {
                return Err(bad(format!("{base}: MXFP8 width {k} must be a positive multiple of 32")));
            }
            if *split && !n.is_multiple_of(2) {
                return Err(bad(format!("{base}: MXFP8 split row count {n} must be even")));
            }
            let rows = e.checked_mul(n).ok_or_else(|| bad(format!("{base}: MXFP8 dimensions ({k}, {n}, {e}) overflow")))?;
            let nb = k / 32;
            let out_row_bytes = nb.checked_mul(34).ok_or_else(|| bad(format!("{base}: MXFP8 row size overflows")))?;
            let expected_w = rows.checked_mul(k).ok_or_else(|| bad(format!("{base}: MXFP8 weight size overflows")))?;
            let expected_sc = rows.checked_mul(nb).ok_or_else(|| bad(format!("{base}: MXFP8 scale size overflows")))?;
            let expected_out = rows.checked_mul(out_row_bytes).ok_or_else(|| bad(format!("{base}: MXFP8 output size overflows")))?;
            let w = src.raw(base)?;
            let sc = src.raw(&format!("{base}_scale"))?;
            if w.len() != expected_w || sc.len() != expected_sc {
                return Err(bad(format!("{base}: unexpected MXFP8 sizes")));
            }
            let lut: Vec<f32> = (0..=255u8).map(e4m3).collect();
            let mut out = vec![0u8; expected_out];
            par_rows(&mut out, out_row_bytes, |row, dst| {
                let (ex, r) = (row / n, row % n);
                let sr = ex * n + src_row(r, n, *split);
                let x: Vec<f32> = (0..k).map(|j| lut[w[sr * k + j] as usize] * e8m0(sc[sr * nb + j / 32])).collect();
                astral_quant::quantize_q8_0_into(&x, dst).map_err(|e| bad(format!("{base}: expert {ex} row {r} (source row {}): {e}", sr % n)))
            })?;
            out
        }
    })
}

/// Whether `dir` holds an Inkling 2 Mini checkpoint (`config.json` with `inkling2_loop`).
pub fn is_inkling_checkpoint(dir: &Path) -> bool {
    std::fs::read(dir.join("config.json")).ok().and_then(|b| serde_json::from_slice::<Json>(&b).ok()).is_some_and(|c| c["model_type"].as_str() == Some("inkling2_loop"))
}

/// Opens an Inkling 2 Mini safetensors checkpoint directory as a [`Gguf`].
pub fn open(dir: impl AsRef<Path>) -> Result<Gguf> {
    let dir = dir.as_ref();
    let cfg: Json = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?).map_err(|e| bad(format!("config.json: {e}")))?;
    if cfg["model_type"].as_str() != Some("inkling2_loop") {
        return Err(bad(format!("{}: model_type {:?}, expected inkling2_loop", dir.display(), cfg["model_type"])));
    }
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("inkling-2-mini").to_string();
    let src = Arc::new(Source::open(dir)?);
    let plan = plan(&src, &cfg)?;
    let dim = cfg["text_config"]["hidden_size"].as_u64().unwrap_or(0) as usize;
    let recipes: HashMap<String, Recipe> = plan.iter().map(|(n, _, _, r)| (n.clone(), r.clone())).collect();
    let tensors = plan.into_iter().map(|(n, d, t, _)| (n, d, t)).collect();
    let read = Box::new(move |info: &TensorInfo| -> Result<Vec<u8>> {
        let r = recipes.get(&info.name).ok_or_else(|| bad(format!("no recipe for {}", info.name)))?;
        build(&src, r, info, dim)
    });
    Gguf::converted(dir.to_path_buf(), metadata(&cfg, &name)?, tensors, read)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture(PathBuf);

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    type TensorFixture<'a> = (&'a str, &'a str, &'a [u64], &'a [u8]);

    fn fixture(name: &str, tensors: &[TensorFixture<'_>]) -> (Fixture, Source) {
        use std::io::Write;

        let path = std::env::temp_dir().join(format!("astral-native-{name}-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        let dir = Fixture(path);
        let mut header = serde_json::Map::new();
        let mut offset = 0;
        for &(name, dtype, shape, bytes) in tensors {
            header.insert(name.into(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}));
            offset += bytes.len();
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = std::fs::File::create(dir.0.join("model.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        for &(_, _, _, bytes) in tensors {
            file.write_all(bytes).unwrap();
        }
        let src = Source::open(&dir.0).unwrap();
        (dir, src)
    }

    #[test]
    fn fp8_decoders() {
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0xb8), -1.0);
        assert_eq!(e4m3(0x7e), 448.0);
        assert_eq!(e4m3(0x01), 2f32.powi(-9));
        assert!(e4m3(0x7f).is_nan());
        assert_eq!(e8m0(127), 1.0);
        assert_eq!(e8m0(130), 8.0);
        assert_eq!(e8m0(0), 2f32.powi(-127));
    }

    #[test]
    fn gate_up_rows_are_split() {
        let n = 8;
        let rows: Vec<usize> = (0..n).map(|r| src_row(r, n, true)).collect();
        assert_eq!(rows, vec![0, 2, 4, 6, 1, 3, 5, 7]);
        assert_eq!(src_row(5, n, false), 5);
    }

    #[test]
    fn native_mxfp8_reports_expert_and_both_row_coordinates() {
        // Expert 1 / source row 1 becomes expert 1 / GGUF row 2 after gate/up split.
        let mut weights = [0x38u8; 2 * 4 * 32];
        weights[(4 + 1) * 32 + 7] = 0x7f;
        let scales = [127u8; 2 * 4];
        let (_dir, src) = fixture("mxfp8-nan", &[("experts", "F8_E4M3", &[2, 4, 32], &weights), ("experts_scale", "U8", &[2, 4, 1], &scales)]);
        let info = TensorInfo { name: "blk.0.ffn_gate_up_exps.weight".into(), dims: vec![32, 4, 2], ty: GgmlType::Q8_0, offset: 0, n_elements: 256, n_bytes: 272 };
        let err = build(&src, &Recipe::Mxfp8ToQ8("experts".into(), true), &info, 0).unwrap_err().to_string();
        assert!(err.contains("experts: expert 1 row 2 (source row 1)"), "{err}");
        assert!(err.contains("non-finite input at block 0, lane 7"), "{err}");
    }

    #[test]
    fn native_rejects_non_finite_float_weights_and_nvfp4_scales() {
        let nf_bf16 = 0x7f80u16.to_le_bytes();
        let nf_f32 = f32::NAN.to_le_bytes();
        let (_dir, src) = fixture(
            "non-finite",
            &[
                ("projection", "BF16", &[1, 1], &nf_bf16),
                ("norm", "F32", &[1], &nf_f32),
                ("experts", "U8", &[1, 1, 32], &[0; 32]),
                ("experts_scale", "F8_E4M3", &[1, 1, 4], &[0x38, 0x38, 0x7f, 0x38]),
                ("experts_amax", "F32", &[1], &1.0f32.to_le_bytes()),
                ("experts_outer_scale_denominator", "F32", &[], &0.0f32.to_le_bytes()),
            ],
        );
        let info = |name: &str, dims: Vec<u64>, ty| {
            let n_elements = dims.iter().product::<u64>();
            let (values, bytes) = GgmlType::layout(ty).unwrap();
            TensorInfo { name: name.into(), dims, ty, offset: 0, n_elements, n_bytes: n_elements / values as u64 * bytes as u64 }
        };
        let bf16 = info("projection", vec![1, 1], GgmlType::Bf16);
        let f32 = info("norm", vec![1], GgmlType::F32);
        let nvfp4 = info("experts", vec![64, 1, 1], GgmlType::Nvfp4);
        let scale = info("experts.scale", vec![1], GgmlType::F32);
        for (info, recipe, message) in [
            (bf16, Recipe::Bf16("projection".into()), "projection: non-finite input at row 0"),
            (f32, Recipe::F32("norm".into(), Xf::Id), "norm: non-finite input at row 0"),
            (nvfp4, Recipe::Nvfp4("experts".into(), false), "experts: non-finite NVFP4 scale for expert 0 row 0"),
            (scale, Recipe::ExpertScale("experts".into()), "experts: non-finite outer scale for expert 0 row 0"),
        ] {
            let err = build(&src, &recipe, &info, 0).unwrap_err().to_string();
            assert!(err.contains(message), "{err}");
        }
    }

    #[test]
    fn bf16_q8_reads_asset_width_and_matches_reference_at_chunk_tail() {
        const K: usize = 2304; // Inkling 2 Mini's embedding width.
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
        let rows = 2 * workers + 1;
        let dims = [rows as u64, K as u64];
        let mut raw: Vec<u8> = (0..rows * K)
            .flat_map(|i| {
                let bits: u16 = if i < K || i % 47 == 0 { 0 } else { (0x3d80 + (i * 19 % 512) as u16) | ((i % 2) as u16) << 15 };
                bits.to_le_bytes()
            })
            .collect();
        let name = "model.llm.embed.weight";
        let (_dir, src) = fixture("bf16-stream", &[(name, "BF16", &dims, &raw)]);
        let (st, t) = src.get(name).unwrap();

        // Independently reproduce the old whole-tensor decode and GGML reference encoder.
        let f32 = st.read_f32(t).unwrap();
        let mut expected = Vec::new();
        for block in f32.as_chunks::<32>().0 {
            let max = block.iter().fold(0f32, |max, x| max.max(x.abs()));
            let d = max / 127.0;
            let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
            expected.extend_from_slice(&astral_quant::f32_to_f16(d).to_le_bytes());
            expected.extend(block.iter().map(|&x| ((x * inv).round() as i8) as u8));
        }

        let mut chunked = vec![0; expected.len()];
        // Each worker receives up to three rows. The first worker has a one-row tail.
        let chunk_bytes = 2 * (K * 2);
        bf16_to_q8(st, t, K, &mut chunked, chunk_bytes).unwrap();
        assert_eq!(chunked, expected);

        let gguf = Gguf::converted(
            "fixture".into(),
            Vec::new(),
            vec![("token_embd.weight".into(), vec![K as u64, rows as u64], GgmlType::Q8_0)],
            Box::new(move |t| build(&src, &Recipe::Q8(name.into()), t, K)),
        )
        .unwrap();
        let info = gguf.tensor("token_embd.weight").unwrap();
        assert_eq!(gguf.read_tensor(info).unwrap(), expected);

        let col = 7;
        let byte = (2 * K + col) * 2;
        raw[byte..byte + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        let (_dir, src) = fixture("bf16-stream-nan", &[(name, "BF16", &dims, &raw)]);
        let (st, t) = src.get(name).unwrap();
        let err = bf16_to_q8(st, t, K, &mut chunked, chunk_bytes).unwrap_err().to_string();
        assert!(err.contains("model.llm.embed.weight: row 2") && err.contains("lane 7"), "{err}");
    }

    fn comparison_error(t: &TensorInfo, native: &[u8], gguf: &[u8]) -> Result<f64> {
        let (values, bytes) = t.ty.layout().unwrap();
        if native.is_empty() || native.len() as u64 != t.n_bytes || gguf.len() != native.len() || !native.len().is_multiple_of(bytes) {
            return Err(bad(format!("{}: incomplete tensor comparison", t.name)));
        }
        let chunk_bytes = 4096 * bytes;
        let (mut ref_max, mut error_max) = (0f64, 0f64);
        for (i, (a, b)) in native.chunks(chunk_bytes).zip(gguf.chunks(chunk_bytes)).enumerate() {
            let count = a.len() / bytes * values;
            let native = astral_quant::dequantize(t.ty, a, count)?;
            let gguf = if a == b { None } else { Some(astral_quant::dequantize(t.ty, b, count)?) };
            for (j, (&x, &y)) in native.iter().zip(gguf.as_deref().unwrap_or(&native)).enumerate() {
                if !x.is_finite() || !y.is_finite() {
                    let element = i * (chunk_bytes / bytes * values) + j;
                    return Err(bad(format!("{}: non-finite compared element {element}: native={x}, GGUF={y}", t.name)));
                }
                ref_max = ref_max.max(f64::from(y).abs());
                error_max = error_max.max((f64::from(x) - f64::from(y)).abs());
            }
        }
        Ok(error_max / ref_max.max(1e-30))
    }

    #[test]
    fn asset_comparison_rejects_identical_and_one_sided_nan() {
        let t = TensorInfo { name: "bias".into(), dims: vec![1], ty: GgmlType::F32, offset: 0, n_elements: 1, n_bytes: 4 };
        let clean = 1.0f32.to_le_bytes();
        let nan = f32::NAN.to_le_bytes();
        assert_eq!(comparison_error(&t, &clean, &clean).unwrap(), 0.0);
        for (lhs, rhs) in [(&nan, &nan), (&nan, &clean), (&clean, &nan)] {
            let err = comparison_error(&t, lhs, rhs).unwrap_err().to_string();
            assert!(err.contains("bias: non-finite compared element 0"), "{err}");
        }
        assert!(comparison_error(&t, &[], &[]).is_err());
    }

    fn write_safetensors(path: &Path, tensors: &[TensorFixture<'_>]) {
        use std::io::Write;

        let mut header = serde_json::Map::new();
        let mut offset = 0;
        for &(name, dtype, shape, bytes) in tensors {
            header.insert(name.into(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}));
            offset += bytes.len();
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        for &(_, _, _, bytes) in tensors {
            file.write_all(bytes).unwrap();
        }
    }

    #[test]
    fn indexed_source_accepts_plain_shard_filenames() {
        let root = std::env::temp_dir().join(format!("astral-native-index-ok-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir(&root).unwrap();
        let dir = Fixture(root);

        write_safetensors(&dir.0.join("model-00001-of-00002.safetensors"), &[("a", "F32", &[1], &1.0f32.to_le_bytes())]);
        write_safetensors(&dir.0.join("model-00002-of-00002.safetensors"), &[("b", "F32", &[1], &2.0f32.to_le_bytes())]);
        std::fs::write(
            dir.0.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors"
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let src = Source::open(&dir.0).unwrap();
        assert!(src.has("a"));
        assert!(src.has("b"));
    }

    #[test]
    fn indexed_source_rejects_invalid_shard_filenames_and_non_strings() {
        let root = std::env::temp_dir().join(format!("astral-native-traversal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir(&root).unwrap();
        let dir = Fixture(root);

        let outside_st = dir.0.join("outside.safetensors");
        write_safetensors(&outside_st, &[("model.llm.embed.weight", "BF16", &[1, 32], &[0u8; 64])]);
        std::fs::write(dir.0.join("outside_canary.txt"), b"CANARY1234567890").unwrap();

        let ckpt = dir.0.join("ckpt");
        std::fs::create_dir(&ckpt).unwrap();
        std::fs::create_dir(ckpt.join("sub")).unwrap();
        write_safetensors(&ckpt.join("sub").join("shard.safetensors"), &[("model.llm.embed.weight", "BF16", &[1, 32], &[0u8; 64])]);
        write_safetensors(&ckpt.join(".hidden.safetensors"), &[("model.llm.embed.weight", "BF16", &[1, 32], &[0u8; 64])]);
        std::fs::write(ckpt.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();

        let abs_outside = outside_st.to_str().unwrap().to_string();
        let invalid_paths = ["../outside.safetensors", "../outside_canary.txt", abs_outside.as_str(), "sub/shard.safetensors", "..\\outside.safetensors", ".hidden.safetensors", ""];
        for shard in invalid_paths {
            std::fs::write(
                ckpt.join("model.safetensors.index.json"),
                serde_json::to_vec(&serde_json::json!({
                    "weight_map": {
                        "model.llm.embed.weight": shard
                    }
                }))
                .unwrap(),
            )
            .unwrap();

            let src_err = Source::open(&ckpt).err().expect("Source::open must reject invalid shard path").to_string();
            assert!(src_err.contains("not a plain file name"), "shard={shard:?} err={src_err}");
            assert!(!src_err.contains("does not fit"), "shard={shard:?} err={src_err}");

            let open_err = open(&ckpt).err().expect("open must reject invalid shard path").to_string();
            assert!(open_err.contains("not a plain file name"), "shard={shard:?} err={open_err}");
            assert!(!open_err.contains("missing tensor"), "shard={shard:?} err={open_err}");

            let model_err = crate::open_model(&ckpt).err().expect("open_model must reject invalid shard path").to_string();
            assert!(model_err.contains("not a plain file name"), "shard={shard:?} err={model_err}");
            assert!(!model_err.contains("missing tensor") && !model_err.contains("does not fit"), "shard={shard:?} err={model_err}");
        }

        let non_strings = [serde_json::json!(123), serde_json::json!(null), serde_json::json!(["model.safetensors"]), serde_json::json!({"file": "model.safetensors"})];
        for val in non_strings {
            std::fs::write(
                ckpt.join("model.safetensors.index.json"),
                serde_json::to_vec(&serde_json::json!({
                    "weight_map": {
                        "model.llm.embed.weight": val
                    }
                }))
                .unwrap(),
            )
            .unwrap();

            let src_err = Source::open(&ckpt).err().expect("Source::open must reject non-string shard").to_string();
            assert!(src_err.contains("shard is not a string"), "val={val} err={src_err}");

            let open_err = open(&ckpt).err().expect("open must reject non-string shard").to_string();
            assert!(open_err.contains("shard is not a string"), "val={val} err={open_err}");
        }
    }

    fn assert_invalid(err: AstralError) -> String {
        assert!(matches!(err, AstralError::Invalid(_)), "expected AstralError::Invalid, got {err:?}");
        err.to_string()
    }

    #[test]
    fn non_finite_bf16_and_f32_guard_zero_and_missing_width() {
        let nf_bf16 = 0x7f80u16.to_le_bytes();
        let nf_f32 = f32::NAN.to_le_bytes();
        let (_dir, src) = fixture("zero-width-nf", &[("projection", "BF16", &[1, 1], &nf_bf16), ("scalar", "F32", &[], &nf_f32)]);

        for dims in [vec![0, 1], vec![]] {
            let info = TensorInfo { name: "projection".into(), dims, ty: GgmlType::Bf16, offset: 0, n_elements: 1, n_bytes: 2 };
            let err = assert_invalid(build(&src, &Recipe::Bf16("projection".into()), &info, 0).unwrap_err());
            assert!(err.contains("projection: non-finite input at element 0"), "{err}");
        }

        let err = assert_invalid(src.f32("scalar").unwrap_err());
        assert!(err.contains("scalar: non-finite input at element 0"), "{err}");
    }

    #[test]
    fn plan_rejects_overflowing_nvfp4_expert_width() {
        let z4 = [0u8; 4];
        let z2 = [0u8; 2];
        let tensors: Vec<TensorFixture<'_>> = vec![
            ("model.llm.embed.weight", "F32", &[1], &z4),
            ("model.llm.embed_norm.weight", "F32", &[1], &z4),
            ("model.llm.unembed.weight", "F32", &[1], &z4),
            ("model.llm.norm.weight", "F32", &[1], &z4),
            ("model.llm.attn_res.output_query", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.wq_du.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.wk_dv.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.wv_dv.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.wo_ud.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.gate_attn.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.wr_du.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.q_l2_clip.scale", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.rel_l2_clip.scale", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.rel_logits_proj.proj", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.attn_sink_proj.weight", "BF16", &[1], &z2),
            ("model.llm.layers.0.attn.k_sconv.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.attn.v_sconv.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.attn_sconv.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.mlp_sconv.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.mlp.gate.weight", "F32", &[1], &z4),
            ("model.llm.layers.0.mlp.gate.bias", "F32", &[1], &z4),
            ("model.llm.attn_res.mlp_queries.0", "F32", &[1], &z4),
            ("model.llm.layers.0.mlp.experts.w13_weight", "U8", &[0, 2, (u64::MAX / 2) + 1], &[]),
        ];
        let (_dir, src) = fixture("plan-kb-overflow", &tensors);
        let cfg = serde_json::json!({
            "text_config": {
                "num_hidden_layers": 1,
                "loop_config": { "core_start": 0, "core_end": 0 }
            }
        });
        let err = assert_invalid(plan(&src, &cfg).unwrap_err());
        assert!(err.contains("expert width") && err.contains("overflows"), "{err}");
    }

    #[test]
    fn transpose_rejects_overflowing_and_mismatched_dimensions() {
        let err = assert_invalid(transpose_f32("t", &[], &[1u64 << 33, 1u64 << 32], false).unwrap_err());
        assert!(err.contains("overflows"), "{err}");

        let err = assert_invalid(transpose_f32("t", &[1.0, 2.0], &[2, 2], false).unwrap_err());
        assert!(err.contains("expects 4 elements, got 2"), "{err}");

        assert_eq!(transpose_f32("t", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], false).unwrap(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(transpose_f32("t", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], true).unwrap(), vec![4.0, 1.0, 5.0, 2.0, 6.0, 3.0]);
    }

    #[test]
    fn q8_rejects_oversized_bytes_bad_width_and_source_mismatch() {
        let bf16_row = [0u8; 64];
        let f32_row = [0u8; 128];
        let (_dir, src) = fixture("q8-checked", &[("w_bf16", "BF16", &[1, 32], &bf16_row), ("w_f32", "F32", &[1, 32], &f32_row)]);

        for name in ["w_bf16", "w_f32"] {
            for (dims, n_bytes) in
                [(vec![], 34), (vec![0, 1], 0), (vec![30, 1], 34), (vec![32, 1], u64::MAX), (vec![32, 1], 68), (vec![32, 1_000_000_000], 1_000_000_000 * 34), (vec![32, 1u64 << 60], 34)]
            {
                let info = TensorInfo { name: name.into(), dims, ty: GgmlType::Q8_0, offset: 0, n_elements: 32, n_bytes };
                assert_invalid(build(&src, &Recipe::Q8(name.into()), &info, 0).unwrap_err());
            }
        }

        let (st, t) = src.get("w_bf16").unwrap();
        let mut out = [0u8; 34];
        assert_invalid(bf16_to_q8(st, t, 0, &mut out, BF16_CHUNK_BYTES).unwrap_err());
        assert_invalid(bf16_to_q8(st, t, 30, &mut out, BF16_CHUNK_BYTES).unwrap_err());
        assert_invalid(bf16_to_q8(st, t, 32, &mut out[..33], BF16_CHUNK_BYTES).unwrap_err());
        let mut oversized = [0u8; 68];
        assert_invalid(bf16_to_q8(st, t, 32, &mut oversized, BF16_CHUNK_BYTES).unwrap_err());
    }

    #[test]
    fn msg_query_rejects_overflowing_indices_and_bad_dims() {
        let zeros = [0u8; 32];
        let (_dir, src) =
            fixture("msg-query-checked", &[("model.llm.middle_cycle_cross_pass_queries", "F32", &[2, 4], &zeros), ("model.llm.middle_cycle_cross_pass_kv_queries", "F32", &[2, 4], &zeros)]);

        let bad_rank = TensorInfo { name: "blk.0.loop_msg_query.weight".into(), dims: vec![4], ty: GgmlType::F32, offset: 0, n_elements: 4, n_bytes: 16 };
        assert_invalid(build(&src, &Recipe::MsgQuery(0), &bad_rank, 4).unwrap_err());

        let bad_cols = TensorInfo { name: "blk.0.loop_msg_query.weight".into(), dims: vec![4, 3], ty: GgmlType::F32, offset: 0, n_elements: 12, n_bytes: 48 };
        assert_invalid(build(&src, &Recipe::MsgQuery(0), &bad_cols, 4).unwrap_err());

        let ok_info = TensorInfo { name: "blk.0.loop_msg_query.weight".into(), dims: vec![4, 4], ty: GgmlType::F32, offset: 0, n_elements: 16, n_bytes: 64 };
        assert_invalid(build(&src, &Recipe::MsgQuery(usize::MAX), &ok_info, 4).unwrap_err());

        let huge_dim = usize::MAX / 2;
        let huge_info = TensorInfo { name: "blk.0.loop_msg_query.weight".into(), dims: vec![huge_dim as u64, 4], ty: GgmlType::F32, offset: 0, n_elements: 0, n_bytes: 0 };
        assert_invalid(build(&src, &Recipe::MsgQuery(1), &huge_info, huge_dim).unwrap_err());
    }

    #[test]
    fn expert_recipes_reject_overflow_alignment_rank_and_odd_split() {
        let (_dir, src) = fixture(
            "expert-checked",
            &[("nv", "U8", &[1, 2, 32], &[0u8; 64]), ("nv_scale", "F8_E4M3", &[1, 2, 4], &[0x38u8; 8]), ("mx", "F8_E4M3", &[1, 2, 32], &[0x38u8; 64]), ("mx_scale", "U8", &[1, 2, 1], &[127u8; 2])],
        );

        for (dims, split) in
            [(vec![64, 2], false), (vec![0, 2, 1], false), (vec![32, 2, 1], false), (vec![64, 3, 1], true), (vec![64, 1u64 << 33, 1u64 << 33], false), (vec![64, 1u64 << 30, 1u64 << 30], false)]
        {
            let info = TensorInfo { name: "nv".into(), dims, ty: GgmlType::Nvfp4, offset: 0, n_elements: 0, n_bytes: 0 };
            assert_invalid(build(&src, &Recipe::Nvfp4("nv".into(), split), &info, 0).unwrap_err());
        }

        for (dims, split) in
            [(vec![32, 2], false), (vec![0, 2, 1], false), (vec![16, 2, 1], false), (vec![32, 3, 1], true), (vec![32, 1u64 << 33, 1u64 << 33], false), (vec![32, 1u64 << 30, 1u64 << 30], false)]
        {
            let info = TensorInfo { name: "mx".into(), dims, ty: GgmlType::Q8_0, offset: 0, n_elements: 0, n_bytes: 0 };
            assert_invalid(build(&src, &Recipe::Mxfp8ToQ8("mx".into(), split), &info, 0).unwrap_err());
        }
    }

    fn minimal_config(hidden_size: u64, core_start: u64, core_end: u64) -> Json {
        serde_json::json!({
            "model_type": "inkling2_loop",
            "text_config": {
                "num_hidden_layers": 1,
                "model_max_length": 64,
                "hidden_size": hidden_size,
                "intermediate_size": 64,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "rms_norm_eps": 1e-5,
                "head_dim": 64,
                "n_routed_experts": 1,
                "num_experts_per_tok": 1,
                "route_scale": 1.0,
                "vocab_size": 32,
                "unpadded_vocab_size": 32,
                "sliding_window_size": 16,
                "rel_extent": 16,
                "local_layer_ids": [0],
                "d_rel": 8,
                "qk_l2_clip_threshold": 1.0,
                "rel_l2_clip_threshold": 1.0,
                "log_scaling_n_floor": 1.0,
                "log_scaling_alpha": 1.0,
                "mlp_gate_softcap": 1.0,
                "mlp_up_softcap": 1.0,
                "n_layers_per_attn_res_block": 1,
                "final_logit_softcapping": 1.0,
                "sconv_kernel_size": 4,
                "loop_config": {
                    "num_passes": 1,
                    "core_start": core_start,
                    "core_end": core_end,
                    "gate_rank": 1,
                    "is_varloop": false
                }
            }
        })
    }

    fn write_minimal_checkpoint(tag: &str, cfg: &Json, w13_dtype: &str, w13_shape: &[u64], w13_bytes: &[u8]) -> Fixture {
        let root = std::env::temp_dir().join(format!("astral-native-{tag}-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let dir = Fixture(root);
        std::fs::write(dir.0.join("config.json"), serde_json::to_vec(cfg).unwrap()).unwrap();

        let bf16_row = [0u8; 64];
        let bf16_one = [0u8; 2];
        let f32_one = 1.0f32.to_le_bytes();
        let f32_two = [1.0f32, 2.0f32].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let w2_bytes = [0u8; 2 * 32];
        let w2_scale = [0x38u8; 2 * 4];
        let mut tensors: Vec<TensorFixture<'_>> = vec![
            ("model.llm.embed.weight", "BF16", &[1, 32], &bf16_row),
            ("model.llm.embed_norm.weight", "F32", &[1], &f32_one),
            ("model.llm.unembed.weight", "BF16", &[1, 32], &bf16_row),
            ("model.llm.norm.weight", "F32", &[1], &f32_one),
            ("model.llm.attn_res.output_query", "F32", &[1], &f32_one),
            ("model.llm.layers.0.attn.wq_du.weight", "BF16", &[1, 32], &bf16_row),
            ("model.llm.layers.0.attn.wk_dv.weight", "BF16", &[1, 32], &bf16_row),
            ("model.llm.layers.0.attn.wv_dv.weight", "BF16", &[1, 32], &bf16_row),
            ("model.llm.layers.0.attn.wo_ud.weight", "BF16", &[1, 32], &bf16_row),
            ("model.llm.layers.0.attn.gate_attn.weight", "BF16", &[1, 32], &bf16_row),
            ("model.llm.layers.0.attn.wr_du.weight", "BF16", &[1, 32], &bf16_row),
            ("model.llm.layers.0.attn.q_l2_clip.scale", "F32", &[1], &f32_one),
            ("model.llm.layers.0.attn.rel_l2_clip.scale", "F32", &[1], &f32_one),
            ("model.llm.layers.0.attn.rel_logits_proj.proj", "F32", &[1, 1], &f32_one),
            ("model.llm.layers.0.attn.attn_sink_proj.weight", "BF16", &[1, 1], &bf16_one),
            ("model.llm.layers.0.attn.k_sconv.weight", "F32", &[1], &f32_one),
            ("model.llm.layers.0.attn.v_sconv.weight", "F32", &[1], &f32_one),
            ("model.llm.layers.0.attn_sconv.weight", "F32", &[1], &f32_one),
            ("model.llm.layers.0.mlp_sconv.weight", "F32", &[1], &f32_one),
            ("model.llm.layers.0.mlp.gate.weight", "F32", &[1], &f32_one),
            ("model.llm.layers.0.mlp.gate.bias", "F32", &[1], &f32_one),
            ("model.llm.attn_res.mlp_queries.0", "F32", &[1], &f32_one),
            ("model.llm.layers.0.mlp.experts.w13_weight", w13_dtype, w13_shape, w13_bytes),
            ("model.llm.layers.0.mlp.experts.w2_weight", "U8", &[1, 2, 32], &w2_bytes),
            ("model.llm.layers.0.mlp.experts.w2_weight_scale", "F8_E4M3", &[1, 2, 4], &w2_scale),
            ("model.llm.layers.0.mlp.experts.w2_weight_amax", "F32", &[1], &f32_one),
            ("model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator", "F32", &[], &f32_one),
            ("model.llm.middle_cycle_cross_pass_queries", "F32", &[2, 1], &f32_two),
            ("model.llm.middle_cycle_cross_pass_kv_queries", "F32", &[2, 1], &f32_two),
        ];
        for ctrl in [
            "model.llm.layers.0.controllers.attn.down_weight",
            "model.llm.layers.0.controllers.attn.forget_weight",
            "model.llm.layers.0.controllers.attn.gain_weight",
            "model.llm.layers.0.controllers.k.down_weight",
            "model.llm.layers.0.controllers.k.forget_weight",
            "model.llm.layers.0.controllers.k.gain_weight",
            "model.llm.layers.0.controllers.v.down_weight",
            "model.llm.layers.0.controllers.v.forget_weight",
            "model.llm.layers.0.controllers.v.gain_weight",
            "model.llm.layers.0.controllers.mlp.down_weight",
            "model.llm.layers.0.controllers.mlp.forget_weight",
            "model.llm.layers.0.controllers.mlp.gain_weight",
        ] {
            tensors.push((ctrl, "F32", &[1], &f32_one));
        }
        write_safetensors(&dir.0.join("model.safetensors"), &tensors);
        dir
    }

    #[test]
    fn plan_rejects_u8_expert_kb_mul_overflow() {
        let cfg = minimal_config(64, 0, 0);
        let dir = write_minimal_checkpoint("kb-overflow", &cfg, "U8", &[0, 2, 1u64 << 63], &[]);
        let err = crate::open_model(&dir.0).err().expect("kb * 2 overflow must be rejected");
        assert!(matches!(err, AstralError::Invalid(_)), "unexpected error variant: {err:?}");
        assert!(err.to_string().contains("overflows"), "{err}");
    }

    #[test]
    fn plan_and_build_reject_odd_split_expert_rows() {
        let cfg = minimal_config(64, 0, 0);
        // Reject odd n = 3 in plan() / open_model() for both NVFP4 ("U8") and MXFP8 ("F8_E4M3").
        let nvfp4_dir = write_minimal_checkpoint("odd-split-nvfp4", &cfg, "U8", &[1, 3, 32], &[0u8; 3 * 32]);
        let err = crate::open_model(&nvfp4_dir.0).err().expect("odd NVFP4 split rows must be rejected");
        assert!(matches!(err, AstralError::Invalid(_)), "unexpected error variant: {err:?}");
        assert!(err.to_string().contains("must be even"), "{err}");

        let mxfp8_dir = write_minimal_checkpoint("odd-split-mxfp8", &cfg, "F8_E4M3", &[1, 3, 32], &[0x38u8; 3 * 32]);
        let err = crate::open_model(&mxfp8_dir.0).err().expect("odd MXFP8 split rows must be rejected");
        assert!(matches!(err, AstralError::Invalid(_)), "unexpected error variant: {err:?}");
        assert!(err.to_string().contains("must be even"), "{err}");

        // Defense-in-depth: direct build() calls also reject odd n = 3 when split = true without panicking.
        let (_dir, src) = fixture(
            "odd-split-direct",
            &[
                ("nvfp4", "U8", &[1, 3, 32], &[0u8; 3 * 32]),
                ("nvfp4_scale", "F8_E4M3", &[1, 3, 4], &[0x38u8; 3 * 4]),
                ("mxfp8", "F8_E4M3", &[1, 3, 32], &[0x38u8; 3 * 32]),
                ("mxfp8_scale", "U8", &[1, 3, 1], &[127u8; 3]),
            ],
        );
        let nvfp4_info = TensorInfo { name: "blk.0.ffn_gate_up_exps.weight".into(), dims: vec![64, 3, 1], ty: GgmlType::Nvfp4, offset: 0, n_elements: 192, n_bytes: 108 };
        let err = build(&src, &Recipe::Nvfp4("nvfp4".into(), true), &nvfp4_info, 0).unwrap_err();
        assert!(matches!(err, AstralError::Invalid(_)), "unexpected error variant: {err:?}");
        assert!(err.to_string().contains("must be even"), "{err}");

        let mxfp8_info = TensorInfo { name: "blk.0.ffn_gate_up_exps.weight".into(), dims: vec![32, 3, 1], ty: GgmlType::Q8_0, offset: 0, n_elements: 96, n_bytes: 102 };
        let err = build(&src, &Recipe::Mxfp8ToQ8("mxfp8".into(), true), &mxfp8_info, 0).unwrap_err();
        assert!(matches!(err, AstralError::Invalid(_)), "unexpected error variant: {err:?}");
        assert!(err.to_string().contains("must be even"), "{err}");
    }

    #[test]
    fn msg_query_validates_bounds_and_overflow_before_allocation() {
        // End-to-end oversized hidden_size = 2^50 must return Invalid without OOM abort.
        let cfg = minimal_config(1u64 << 50, 0, 1);
        let dir = write_minimal_checkpoint("msg-query-huge", &cfg, "U8", &[1, 2, 32], &[0u8; 2 * 32]);
        let gguf = crate::open_model(&dir.0).unwrap();
        let info = gguf.tensor("blk.0.loop_msg_query.weight").unwrap();
        let err = gguf.read_tensor(info).unwrap_err();
        assert!(matches!(err, AstralError::Invalid(_)), "unexpected error variant: {err:?}");
        assert!(err.to_string().contains("no row 0"), "{err}");

        // Direct build() checks for dim == 0, oversized dim, and layer/row index overflow.
        let f32_two = [1.0f32, 2.0f32].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let (_dir, src) =
            fixture("msg-query-direct", &[("model.llm.middle_cycle_cross_pass_queries", "F32", &[2, 1], &f32_two), ("model.llm.middle_cycle_cross_pass_kv_queries", "F32", &[2, 1], &f32_two)]);
        for (layer_idx, dim, needle) in [
            (0, 0, "hidden_size is 0"),
            (0, 1usize << 50, "no row 0"),
            (usize::MAX, 1, "overflows"),
            (usize::MAX / 2 + 1, 1, "overflows"),
            (usize::MAX / 2, 2, "overflows"),
            (1, usize::MAX / 2, "overflows"),
        ] {
            let dummy_info = TensorInfo { name: "blk.0.loop_msg_query.weight".into(), dims: vec![dim as u64, 4], ty: GgmlType::F32, offset: 0, n_elements: 0, n_bytes: 0 };
            let err = build(&src, &Recipe::MsgQuery(layer_idx), &dummy_info, dim).unwrap_err();
            assert!(matches!(err, AstralError::Invalid(_)), "unexpected error variant: {err:?}");
            assert!(err.to_string().contains(needle), "layer={layer_idx} dim={dim} err={err}");
        }
    }

    #[test]
    fn expert_recipes_handle_zero_dims_and_overflow() {
        let (_dir, src) = fixture("expert-edge", &[("empty", "U8", &[0, 2, 32], &[]), ("empty_scale", "F8_E4M3", &[0, 2, 4], &[])]);

        // Zero-sized tensors (e == 0 or n == 0) succeed with empty output and no division by zero.
        for (dims, ty, recipe) in [
            (vec![64, 2, 0], GgmlType::Nvfp4, Recipe::Nvfp4("empty".into(), true)),
            (vec![64, 0, 2], GgmlType::Nvfp4, Recipe::Nvfp4("empty".into(), true)),
            (vec![32, 2, 0], GgmlType::Q8_0, Recipe::Mxfp8ToQ8("empty".into(), true)),
            (vec![32, 0, 2], GgmlType::Q8_0, Recipe::Mxfp8ToQ8("empty".into(), true)),
        ] {
            let info = TensorInfo { name: "blk.0.ffn_gate_up_exps.weight".into(), dims, ty, offset: 0, n_elements: 0, n_bytes: 0 };
            assert!(build(&src, &recipe, &info, 0).unwrap().is_empty());
        }

        // Overflowing dimension products return AstralError::Invalid before allocation.
        let nvfp4_overflow = TensorInfo { name: "blk.0.ffn_gate_up_exps.weight".into(), dims: vec![64, 1 << 32, 1 << 32], ty: GgmlType::Nvfp4, offset: 0, n_elements: 0, n_bytes: 0 };
        let err = build(&src, &Recipe::Nvfp4("empty".into(), false), &nvfp4_overflow, 0).unwrap_err();
        assert!(matches!(err, AstralError::Invalid(_)), "unexpected error variant: {err:?}");
        assert!(err.to_string().contains("overflow"), "{err}");

        let mxfp8_overflow = TensorInfo { name: "blk.0.ffn_gate_up_exps.weight".into(), dims: vec![32, 1 << 32, 1 << 32], ty: GgmlType::Q8_0, offset: 0, n_elements: 0, n_bytes: 0 };
        let err = build(&src, &Recipe::Mxfp8ToQ8("empty".into(), false), &mxfp8_overflow, 0).unwrap_err();
        assert!(matches!(err, AstralError::Invalid(_)), "unexpected error variant: {err:?}");
        assert!(err.to_string().contains("overflow"), "{err}");
    }

    /// Compares every tensor of a checkpoint with a GGUF conversion of it. Run with
    /// `ASTRAL_TEST_CKPT=<dir> ASTRAL_TEST_GGUF=<file> cargo test -p astral-loader -- --ignored`.
    #[test]
    #[ignore]
    fn matches_gguf_conversion() {
        let ckpt = astral_core::settings::var_os("ASTRAL_TEST_CKPT").filter(|p| !p.is_empty()).expect("set ASTRAL_TEST_CKPT to the native checkpoint directory");
        let gguf = astral_core::settings::var_os("ASTRAL_TEST_GGUF").filter(|p| !p.is_empty()).expect("set ASTRAL_TEST_GGUF to the reference GGUF file");
        let a = open(&ckpt).unwrap();
        let b = Gguf::open(&gguf).unwrap();
        let mut names_a: Vec<&str> = a.tensors.iter().map(|t| t.name.as_str()).collect();
        let mut names_b: Vec<&str> = b.tensors.iter().map(|t| t.name.as_str()).collect();
        names_a.sort_unstable();
        names_b.sort_unstable();
        assert!(!names_a.is_empty(), "no tensors in native checkpoint");
        assert_eq!(names_a, names_b, "tensor sets differ");
        let (mut same, mut close, mut differ) = (0, 0, Vec::new());
        for tb in &b.tensors {
            let ta = a.tensor(&tb.name).unwrap();
            assert_eq!((&ta.dims, ta.ty), (&tb.dims, tb.ty), "{}: dims/type", tb.name);
            let (ra, rb) = (a.read_tensor(ta).unwrap(), b.read_tensor(tb).unwrap());
            let err = comparison_error(tb, &ra, &rb).unwrap();
            if ra == rb {
                same += 1;
            } else if err < 1e-6 {
                close += 1;
            } else {
                differ.push(format!("{} rel err {err:.2e}", tb.name));
            }
        }
        eprintln!("{} tensors compared: {same} byte-identical, {close} equal within 1e-6, {} differ", b.tensors.len(), differ.len());
        assert!(differ.is_empty(), "{differ:#?}");
    }
}
