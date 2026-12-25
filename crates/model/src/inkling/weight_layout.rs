// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD

use super::{bad, Config};
use astral_core::Result;
use astral_loader::Gguf;
use astral_quant::GgmlType::{self, Bf16, Nvfp4, F16, F32, Q8_0};

const FLOAT: &[GgmlType] = &[F32, Bf16, F16];
const GEMV: &[GgmlType] = &[F32, Bf16, Q8_0, Nvfp4];

/// Check GGML axis order against the runtime's consumers before reading or uploading weights.
pub(super) fn validate(g: &Gguf, c: &Config) -> Result<()> {
    let check = |name: &str, dims: &[u64], types: &[GgmlType]| -> Result<()> {
        let t = g.tensor(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
        if t.dims != dims {
            return Err(bad(format!("{name}: GGML dims {:?}, expected {dims:?}", t.dims)));
        }
        if !types.contains(&t.ty) {
            return Err(bad(format!("{name}: type {}, expected one of {types:?}", t.ty.name())));
        }
        Ok(())
    };
    let check_mat = |name: &str, dims: &[u64]| -> Result<()> {
        check(&format!("{name}.weight"), dims, GEMV)?;
        let scale = format!("{name}.scale");
        if g.tensor(&scale).is_some() {
            check(&scale, &[dims.get(2).copied().unwrap_or(1)], FLOAT)?;
        }
        Ok(())
    };
    let axis = |name: &str, value: u64| {
        if (1..=u32::MAX as u64).contains(&value) {
            Ok(value)
        } else {
            Err(bad(format!("{name}: invalid weight dimension {value}")))
        }
    };
    let axis_key = |key: &str| {
        let value = g.arch_key(key).and_then(|v| v.as_u64()).ok_or_else(|| bad(format!("missing key {key}")))?;
        axis(key, value)
    };
    let d = axis("embedding_length", c.dim as u64)?;
    let h = axis("attention.head_count", c.heads as u64)?;
    let kh = axis("attention.head_count_kv", c.kv_heads as u64)?;
    let hd = axis("attention.key_length", c.head_dim as u64)?;
    let rel = axis_key("attention.relative_length")?;
    let extent = axis_key("attention.relative_extent")?;
    let q = axis("query width", h * hd)?;
    let kv = axis("KV width", kh * hd)?;
    let r = axis("relative projection width", h * rel)?;
    let f = axis("expert_feed_forward_length", c.n_ff_exp as u64)?;
    let e = axis("expert_count", c.n_expert as u64)?;
    // The router keeps at most 32 picks, and the activation planes of a prefill chunk are indexed with 32 bits.
    if !(1..=32.min(e)).contains(&(c.n_expert_used as u64)) || f > u64::from(u16::MAX) {
        return Err(bad(format!("{} of {e} experts used, of width {f}: out of range", c.n_expert_used)));
    }
    let v = axis("vocab_size", c.vocab_padded as u64)?;
    let taps = axis_key("shortconv.l_cache")?;
    if taps != 4 {
        return Err(bad(format!("shortconv.l_cache: Inkling kernels require 4 taps, got {taps}")));
    }
    let dyn_taps = axis("dynamic convolution width", kh * taps)?;
    let rank = axis_key("loop.gate_rank")?;
    let gate_up = axis("expert gate/up width", 2 * f)?;
    let ctrl_in = axis("loop controller input width", 2 * d)?;

    for name in ["token_embd", "output"] {
        check_mat(name, &[d, v])?;
    }
    for name in ["token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"] {
        check(name, &[d], FLOAT)?;
    }
    for (i, &swa) in c.swa.iter().enumerate() {
        let b = |name: &str| format!("blk.{i}.{name}");
        for (name, dims) in [
            ("attn_rel_bias.weight", [rel, extent]),
            ("attn_rel_clip.weight", [rel, h]),
            ("attn_q_clip.weight", [hd, h]),
            ("attn_k_conv.weight", [taps, kv]),
            ("attn_v_conv.weight", [taps, kv]),
            ("attn_post_conv.weight", [taps, d]),
            ("ffn_post_conv.weight", [taps, d]),
        ] {
            check(&b(name), &dims, FLOAT)?;
        }
        for (name, dims) in
            [("attn_q", [d, q]), ("attn_k", [d, kv]), ("attn_v", [d, kv]), ("attn_output", [q, d]), ("attn_gate", [d, q]), ("attn_rel", [d, r]), ("attn_sink_proj", [d, h]), ("ffn_gate_inp", [d, e])]
        {
            check_mat(&b(name), &dims)?;
        }
        for name in ["ffn_res_query.weight", "ffn_norm.weight"] {
            check(&b(name), &[d], FLOAT)?;
        }
        if swa {
            check(&b("attn_norm.weight"), &[d], FLOAT)?;
        } else {
            for which in ["q", "k", "v"] {
                check(&b(&format!("attn_{which}_inp_norm.weight")), &[d], FLOAT)?;
            }
            for which in ["k", "v"] {
                check_mat(&b(&format!("attn_{which}_conv_proj")), &[d, dyn_taps])?;
            }
        }
        let name = b("attn_res_query.weight");
        if let Some(t) = g.tensor(&name) {
            // Full attention can also share a single query between Q, K and V.
            let dims: &[u64] = if swa || t.dims == [d] { &[d] } else { &[d, 3] };
            check(&name, dims, FLOAT)?;
        }
        let name = b("exp_probs_b.bias");
        if g.tensor(&name).is_some() {
            check(&name, &[e], FLOAT)?;
        }
        for (name, dims) in [("ffn_gate_up_exps", [d, gate_up, e]), ("ffn_down_exps", [f, d, e])] {
            check_mat(&b(name), &dims)?;
        }
        if (c.core_start..c.core_end).contains(&i) {
            check(&b("loop_msg_query.weight"), &[d, 4], FLOAT)?;
            for which in ["q", "k", "v", "ffn"] {
                check_mat(&b(&format!("loop_{which}_ctrl_down")), &[ctrl_in, rank])?;
                for kind in ["gain", "forget"] {
                    check(&b(&format!("loop_{which}_ctrl_{kind}.weight")), &[rank, d], FLOAT)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use astral_loader::Value;

    fn model(rel_bias: Vec<u64>, ty: GgmlType, taps: u32) -> (Gguf, Config) {
        let metadata = [("attention.relative_length", 16), ("attention.relative_extent", 1024), ("shortconv.l_cache", taps), ("loop.gate_rank", 8)];
        let mut metadata: Vec<_> = metadata.into_iter().map(|(k, n)| (format!("inkling2_loop.{k}"), Value::U32(n))).collect();
        metadata.push(("general.architecture".into(), Value::Str("inkling2_loop".into())));
        let mut tensors: Vec<(_, _, _)> =
            [("token_embd.weight", &[32, 64][..]), ("output.weight", &[32, 64]), ("token_embd_norm.weight", &[32]), ("output_norm.weight", &[32]), ("output_res_query.weight", &[32])]
                .into_iter()
                .map(|(name, dims)| (name.into(), dims.to_vec(), F32))
                .collect();
        for (name, dims) in [
            ("attn_rel_clip.weight", &[16, 3][..]),
            ("attn_q_clip.weight", &[16, 3]),
            ("attn_k_conv.weight", &[4, 16]),
            ("attn_v_conv.weight", &[4, 16]),
            ("attn_post_conv.weight", &[4, 32]),
            ("ffn_post_conv.weight", &[4, 32]),
            ("attn_q.weight", &[32, 48]),
            ("attn_k.weight", &[32, 16]),
            ("attn_v.weight", &[32, 16]),
            ("attn_output.weight", &[48, 32]),
            ("attn_gate.weight", &[32, 48]),
            ("attn_rel.weight", &[32, 48]),
            ("attn_sink_proj.weight", &[32, 3]),
            ("attn_k_conv_proj.weight", &[32, 4]),
            ("attn_v_conv_proj.weight", &[32, 4]),
            ("attn_q_inp_norm.weight", &[32]),
            ("attn_k_inp_norm.weight", &[32]),
            ("attn_v_inp_norm.weight", &[32]),
            ("attn_res_query.weight", &[32, 3]),
            ("ffn_res_query.weight", &[32]),
            ("ffn_norm.weight", &[32]),
            ("ffn_gate_inp.weight", &[32, 2]),
            ("ffn_gate_up_exps.weight", &[32, 64, 2]),
            ("ffn_down_exps.weight", &[32, 32, 2]),
            ("loop_msg_query.weight", &[32, 4]),
        ] {
            tensors.push((format!("blk.0.{name}"), dims.to_vec(), F32));
        }
        for which in ["q", "k", "v", "ffn"] {
            for (kind, dims) in [("down", [64, 8]), ("gain", [8, 32]), ("forget", [8, 32])] {
                tensors.push((format!("blk.0.loop_{which}_ctrl_{kind}.weight"), dims.to_vec(), F32));
            }
        }
        tensors.push(("blk.0.attn_rel_bias.weight".into(), rel_bias, ty));
        let g = Gguf::converted("fixture".into(), metadata, tensors, Box::new(|_| panic!("preflight must not read weights"))).unwrap();
        let c = Config {
            n_layer: 1,
            dim: 32,
            heads: 3,
            kv_heads: 1,
            head_dim: 16,
            n_expert: 2,
            n_expert_used: 1,
            n_ff_exp: 32,
            vocab_padded: 64,
            vocab: 64,
            core_start: 0,
            core_end: 1,
            passes: 2,
            swa: vec![false],
            n_swa: 1024,
            n_rel: 16,
            rel_extent: 1024,
            rms_eps: 1e-5,
            qk_clip: 22.0,
            rel_clip: 8.0,
            log_floor: 8192.0,
            log_alpha: 0.1,
            situ_beta: 4.0,
            situ_lb: 25.0,
            expert_scale: 1.0,
            softcap: 30.0,
            attn_res_block: 1,
            varying: false,
        };
        (g, c)
    }

    #[test]
    fn rejects_convolution_taps_the_kernels_do_not_implement() {
        let (g, c) = model(vec![16, 1024], F32, 5);
        assert!(validate(&g, &c).unwrap_err().to_string().contains("require 4 taps, got 5"));
    }

    #[test]
    fn model_layout_checks_relative_bias_axes_and_type_before_reading_weights() {
        let (g, c) = model(vec![16, 1024], F32, 4);
        validate(&g, &c).unwrap();

        let (g, c) = model(vec![1024, 16], F32, 4);
        let err = validate(&g, &c).unwrap_err().to_string();
        assert!(err.contains("blk.0.attn_rel_bias.weight: GGML dims [1024, 16], expected [16, 1024]"), "{err}");

        let (g, c) = model(vec![16, 1024], GgmlType::I32, 4);
        let err = validate(&g, &c).unwrap_err().to_string();
        assert!(err.contains("blk.0.attn_rel_bias.weight: type i32"), "{err}");
    }
}
