// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! GPU self-test (spec 08 L2/L3): each kernel against its CPU reference, the CPU and
//! CUDA backends on identical code, the VMM arena, and CUDA-graph replay vs eager.

use crate::{compare, ErrorStats, Rng};
use astral_core::{AstralError, Result};
use astral_gpu::{BlockPool, Context, DevMut, DeviceBuffer, Event, PinnedBuffer, Stream, VirtualRange};
use astral_kernels::backend::{rmsnorm_chain, CpuBackend, CudaBackend};
use astral_kernels::ops::{GemmMxfp4MmaF32, Gemv, GemvMatrix, GemvMxfp4F32, GemvType, QAct, RmsNormF32};
use astral_kernels::{reference, KernelRegistry};
use astral_mem::{GpuArena, SlabPool};
use serde::Serialize;
use std::sync::Arc;
use std::time::Instant;

mod attn;
mod base;
mod experts;
mod gemm;
mod rows;
mod select;
mod streams;
use attn::*;
use base::*;
use experts::*;
use gemm::*;
use rows::*;
use select::*;
use streams::*;

#[derive(Debug, Clone, Serialize)]
pub struct CaseResult {
    pub kernel: &'static str,
    pub case: String,
    pub error: ErrorStats,
    pub tolerance: f64,
    pub pass: bool,
    /// Free-form measurement attached to the case (e.g. timings).
    pub info: Option<String>,
}

/// RMSNorm f32 tolerance: f32 accumulation + rsqrtf vs f64 reference.
const RMSNORM_TOL: f64 = 2e-5;
/// 48 chained norms compound rounding; still far below any model-level effect.
const CHAIN_TOL: f64 = 2e-4;

fn exact(kernel: &'static str, case: String, pass: bool, info: Option<String>) -> CaseResult {
    let error = ErrorStats { max_abs: if pass { 0.0 } else { f64::INFINITY }, max_scaled: if pass { 0.0 } else { f64::INFINITY }, worst_index: 0 };
    CaseResult { kernel, case, error, tolerance: 0.0, pass, info }
}

/// A group of cases, named after its function.
type Group = (&'static str, fn(&Arc<Context>, &mut Vec<CaseResult>) -> Result<()>);

const GROUPS: [Group; 61] = [
    ("rmsnorm", rmsnorm_cases),
    ("backend", backend_cases),
    ("arena", arena_cases),
    ("bump", bump_cases),
    ("block_pool", block_pool_cases),
    ("prefix_copy", prefix_copy_cases),
    ("graph", graph_cases),
    ("mxfp4", mxfp4_cases),
    ("mxfp4_mma", mxfp4_mma_cases),
    ("gemv", gemv_cases),
    ("gemv_launch", gemv_launch_cases),
    ("gemv_shared", gemv_shared_cases),
    ("items1", items1_cases),
    ("split_k", split_k_cases),
    ("q8_mma4", q8_mma4_cases),
    ("q8_s8_l", q8_s8_l_cases),
    ("bf16_m", bf16_m_cases),
    ("gdn_r8", gdn_r8_cases),
    ("hc_mix2", hc_mix2_cases),
    ("hc_lazy", hc_lazy_cases),
    ("preq", preq_cases),
    ("iq_swq", iq_swq_cases),
    ("comb_inj", comb_inj_cases),
    ("comb_rms", comb_rms_cases),
    ("router_fused", router_fused_cases),
    ("head_tc", head_tc_cases),
    ("head_split", head_split_cases),
    ("q6_dense", q6_dense_cases),
    ("bf16_mma", bf16_mma_cases),
    ("qx_share", qx_share_cases),
    ("mix_q", mix_q_cases),
    ("pf_f16s", pf_f16s_cases),
    ("ctrl_rms_q8", ctrl_rms_q8_cases),
    ("f16acc", f16acc_cases),
    ("sample", sample_cases),
    ("df2_select", df2_select_cases),
    ("dsp_commit", dsp_commit_cases),
    ("q4_argmax", q4_argmax_cases),
    ("q4_moe_group", q4_moe_group_cases),
    ("q4_moe_sort", q4_moe_sort_cases),
    ("q4_p1", q4_p1_cases),
    ("q4_iq", q4_iq_cases),
    ("q4_iq_group", q4_iq_group_cases),
    ("q4_iq_mma", q4_iq_mma_cases),
    ("q4_iq_s8", q4_iq_s8_cases),
    ("q4_iq_lb", q4_iq_lb_cases),
    ("q4_hc_mix_tc", q4_hc_mix_tc_cases),
    ("q4_hc_pack", q4_hc_pack_cases),
    ("q4_draft_attn2", q4_draft_attn2_cases),
    ("q4_hc_tile", q4_hc_tile_cases),
    ("q4_idx_rows", q4_idx_rows_cases),
    ("q4_idx_k16", q4_idx_k16_cases),
    ("q4_qsa_keep_all", q4_qsa_keep_all_cases),
    ("q4_topk2", q4_topk2_cases),
    ("q4_idx_g", q4_idx_g_cases),
    ("q4_sparse_group", q4_sparse_group_cases),
    ("q4_kv8", q4_kv8_cases),
    ("q4_rows_idx_fuse", q4_rows_idx_fuse_cases),
    ("q4_rows_gdn_fuse", q4_rows_gdn_fuse_cases),
    ("q4_rows_attn_fuse", q4_rows_attn_fuse_cases),
    ("q4_rows_draft_tc", q4_rows_draft_tc_cases),
    ("q4_rows_draft_fuse", q4_rows_draft_fuse_cases),
];

/// Runs every group, or those `ASTRAL_SELFTEST_ONLY` names (separated by commas): all of them need more device memory than a
/// running server leaves. An unknown name is an error, so a filter never passes by running nothing.
pub fn run(ctx: &Arc<Context>) -> Result<Vec<CaseResult>> {
    let only = astral_core::settings::var("ASTRAL_SELFTEST_ONLY").ok();
    let only: Option<Vec<&str>> = only.as_deref().map(|o| o.split(',').map(str::trim).collect());
    if let Some(name) = only.iter().flatten().find(|o| !GROUPS.iter().any(|g| g.0 == **o)) {
        let known: Vec<&str> = GROUPS.iter().map(|g| g.0).collect();
        return Err(AstralError::Invalid(format!("ASTRAL_SELFTEST_ONLY: no group {name:?} (known: {})", known.join(", "))));
    }
    let mut out = Vec::new();
    for (name, cases) in GROUPS {
        if only.as_ref().is_none_or(|o| o.contains(&name)) {
            cases(ctx, &mut out)?;
        }
    }
    Ok(out)
}
