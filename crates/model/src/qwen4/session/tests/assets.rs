// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD

use super::{temp_dir, write_safetensors};
use crate::qwen4::config::{tests::release, Qwen4Spec};
use crate::qwen4::draft::draft_ring;
use crate::qwen4::draft_ref::{tests::release_config, Draft, DraftSpec};
use crate::qwen4::plan::ExecutionPlan;
use crate::qwen4::session::drafts::draft_plan;
use astral_loader::safetensors_set::SafetensorsSet;
use serde_json::json;

#[test]
fn draft_attachment_checks_each_tap_and_the_original_trunk() {
    let s = Qwen4Spec::from_value(&release()).unwrap();
    let mut d = DraftSpec::from_value(&release_config()).unwrap();
    let mut trunk = ExecutionPlan::trunk(&s, None).unwrap();
    let plan = draft_plan(&s, &trunk, &d).unwrap();
    let writes = plan.tap_writes(s.hidden as usize);
    assert_eq!(writes.iter().map(|t| t.visit).collect::<Vec<_>>(), [20, 24, 28, 32, 36]);
    assert_eq!(writes[4].cols, (8192, 10240));
    assert!(draft_ring(&d, 1024, s.vocab as usize, 4096).is_err());
    assert!(draft_ring(&d, 2048, s.vocab as usize - 1, 4096).is_err());
    trunk.visits[7].state_slot = 0;
    assert!(draft_plan(&s, &trunk, &d).is_err());
    trunk = ExecutionPlan::trunk(&s, None).unwrap();
    for id in [31, 39, u32::MAX as usize] {
        d.target_layer_ids[4] = id;
        assert!(draft_plan(&s, &trunk, &d).is_err());
    }
}

#[test]
fn draft_headers_and_cpu_reader_use_the_same_tensor_contract() {
    let dir = temp_dir("draft-headers");
    let mut config = release_config();
    config["num_hidden_layers"] = json!(1);
    config["layer_types"] = json!(["sliding_attention"]);
    config["hidden_size"] = json!(32);
    config["num_attention_heads"] = json!(2);
    config["num_key_value_heads"] = json!(1);
    config["intermediate_size"] = json!(64);
    config["vocab_size"] = json!(48);
    config["draft_vocab_size"] = json!(48);
    config["dflash_config"]["selector_rank"] = json!(16);
    config["dflash_config"]["mask_token_id"] = json!(47);
    config["dflash_config"]["target_layer_ids"] = json!([1, 4]);
    std::fs::write(dir.0.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let spec = DraftSpec::from_dir(&dir.0).unwrap();
    let mut tensors = Vec::new();
    let mut add = |name: &'static str, shape: &[u64]| {
        let n = shape.iter().product::<u64>() as usize;
        tensors.push((name, "BF16", shape.to_vec(), vec![0; n * 2]));
    };
    add("fc.weight", &[32, 64]);
    add("candidate_selector.hidden_projection.weight", &[16, 32]);
    add("candidate_selector.predecessor_codebook", &[48, 16]);
    add("candidate_selector.successor_codebook", &[48, 16]);
    add("hidden_norm.weight", &[32]);
    add("norm.weight", &[32]);
    add("layers.0.self_attn.q_proj.weight", &[256, 32]);
    add("layers.0.self_attn.k_proj.weight", &[128, 32]);
    add("layers.0.self_attn.v_proj.weight", &[128, 32]);
    add("layers.0.self_attn.o_proj.weight", &[32, 256]);
    add("layers.0.self_attn.q_norm.weight", &[128]);
    add("layers.0.self_attn.k_norm.weight", &[128]);
    add("layers.0.mlp.gate_proj.weight", &[64, 32]);
    add("layers.0.mlp.up_proj.weight", &[64, 32]);
    add("layers.0.mlp.down_proj.weight", &[32, 64]);
    add("layers.0.attention_conv.kernel_projection.weight", &[8, 32]);
    add("layers.0.mlp_conv.kernel_projection.weight", &[8, 32]);
    add("layers.0.attention_conv.base_kernel", &[2, 2, 32]);
    add("layers.0.mlp_conv.base_kernel", &[2, 2, 32]);
    add("layers.0.input_layernorm.weight", &[32]);
    add("layers.0.post_attention_layernorm.weight", &[32]);
    let headers = |tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]| {
        write_safetensors(&dir.0, tensors);
        SafetensorsSet::open(&dir.0).unwrap()
    };
    let original = headers(&tensors);
    let w = spec.weights(&original, 32).unwrap();
    assert_eq!(w.fc.shape, [32, 64]);
    assert_eq!(w.pred.shape, [48, 16]);
    assert!(spec.weights(&original, 64).is_err());
    let cpu = Draft::open(&dir.0).unwrap();
    assert_eq!((cpu.target_hidden, cpu.layers[0].q_proj.len(), cpu.layers[0].k_proj.len()), (32, 256 * 32, 128 * 32));
    assert!(spec.weights(&headers(&tensors[1..]), 32).is_err());
    for name in ["fc.weight", "candidate_selector.successor_codebook", "layers.0.mlp.down_proj.weight", "layers.0.attention_conv.base_kernel"] {
        let mut bad = tensors.clone();
        let i = bad.iter().position(|t| t.0 == name).unwrap();
        bad[i].1 = "F16";
        assert!(spec.weights(&headers(&bad), 32).is_err());
        bad[i].1 = "BF16";
        bad[i].2.reverse();
        assert!(spec.weights(&headers(&bad), 32).is_err());
        bad[i].0 = "unexpected.weight";
        assert!(spec.weights(&headers(&bad), 32).is_err());
    }
}
