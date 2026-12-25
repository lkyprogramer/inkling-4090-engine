// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Typed launchers for `cu/qwen4.cu` (Qwen4-35B-A3B: gated residual, PLE, sigmoid-gated GDN
//! norm, QSA indexer and sparse reader, MoE plumbing). Each checks buffer sizes and shapes
//! before launching; device-side positions are clamped by the kernels. The CPU references are
//! `astral_model::qwen4::{reference, gdn_ref, qsa_ref, model_ref}`.

use crate::ops::{GemvMatrix, GemvType, QAct};
use crate::KernelRegistry;
use astral_core::{AstralError, Result};
use astral_gpu::{param, Dev, DevMut, DeviceBuffer, DeviceCopy, DevicePtr, Function, LaunchConfig, Stream};

fn invalid(m: String) -> AstralError {
    AstralError::Invalid(m)
}

/// L4 (`ASTRAL_Q4_PF_BF16S` / `ASTRAL_Q4_PF_F16S`): whether residual-stream values of type `T` are 16-bit (BF16 or f16) rather than f32.
fn bf16_streams<T>(what: &str) -> Result<bool> {
    match std::mem::size_of::<T>() {
        4 => Ok(false),
        2 => Ok(true),
        n => Err(invalid(format!("qwen4 {what}: {n}-byte stream values"))),
    }
}

fn need(what: &str, have: usize, want: usize) -> Result<()> {
    if have < want {
        return Err(invalid(format!("qwen4 {what}: buffer has {have} elements, need {want}")));
    }
    Ok(())
}

/// QSA head size of [`Qwen4Ops::attn_sparse`] (`Q4_HD`).
pub const Q4_HD: u32 = 256;
/// Kept blocks per split of the sparse reader (`SPARSE_SB`).
pub const SPARSE_SB: u32 = 16;
/// Tokens per block of `astral_q4_hc_mix_tiled` (`HC_TT`); each block covers 16 columns.
pub const HC_TT: u32 = 32;
/// Largest lowrank `astral_q4_hc_mix_tiled` takes (32 `HC_RJ`).
pub const HC_TILE_MAX_R: u32 = 256;
/// Launches of more tokens than this (prefill) take `astral_q4_hc_mix_tiled`; verify and decode keep `astral_q4_hc_mix`.
pub const HC_TILE_MIN_T: u32 = 8;
/// Largest router top-k of [`Qwen4Ops::router`].
pub const ROUTER_MAX_K: u32 = 16;
/// M4-D: the most heads per KV head `astral_q4_attn_sparse8_g` takes (`SPARSE_HG`).
pub const SPARSE_HG: u32 = 8;
/// M4-D: launches of more tokens than this (prefill) take `astral_q4_attn_sparse8_g`; verify and decode keep
/// `astral_q4_attn_sparse8`.
pub const SPARSE_G_MIN_T: u32 = 8;
/// M4-B: query rows per block of `astral_q4_idx_score_rt` (64 block keys each), and the most shared memory their
/// queries may take.
pub const IDX_RT: u32 = 16;
pub const IDX_RT_SMEM: u32 = 48 << 10;
/// Q4-21: [`Qwen4Ops::idx_select`]'s group multiple under `ASTRAL_Q4_IDX_G=1`: two 64-row score tiles, and one top-k block per
/// SM of a 128-SM part (RTX 4090).
pub const IDX_G: u32 = 128;
/// Q4-21: dynamic shared memory of `astral_q4_idx_score_mma2`: 64 query rows and 128 block keys of 136 f16.
const IDXM2_SMEM: u32 = (64 + 128) * 136 * 2;
/// Q4-21 (`ASTRAL_Q4_TOPK_SEG`): scores per segment, the most candidates the merge holds (keys and indexes in shared memory),
/// and the largest group it takes.
pub(crate) const TOPK_SEG_S: u32 = 4096;
/// Q4-21 (`ASTRAL_Q4_ARGMAX_MB`): blocks per row of `astral_q4_argmax_part`, and the most rows a session's partials hold.
pub const ARGMAX_MB_P: u32 = 128;
pub const ARGMAX_MB_ROWS: u32 = 64;
/// S4-a (`ASTRAL_Q4_SAMPLE_SEL`): blocks per row of [`Qwen4Ops::sample_sel`].
pub const SAMPLE_SEL_B: u32 = 64;

/// S4-a: the u32 scratch [`Qwen4Ops::sample_sel`] needs for `rows` rows.
pub fn sample_sel_scratch(rows: usize) -> usize {
    rows * (3 * SAMPLE_SEL_B as usize + 1024 + 16)
}
pub(crate) const TOPK_SEG_CAP: u32 = 8192;
const TOPK_SEG_ROWS: u32 = 16;
/// L4 (`ASTRAL_Q4_TOPK4`): dynamic shared memory of `astral_q4_idx_topk4`: 8,192 histogram bins and 8,192 candidate keys and
/// indexes (u32 each).
const TOPK4_SMEM: u32 = (8192 + 2 * 8192) * 4;

/// Gate of the GDN output norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormGate {
    Silu = 0,
    Sigmoid = 1,
}

/// Splits of the sparse reader for at most `max_kept` kept blocks (plus the tail split).
pub fn sparse_max_splits(max_kept: u32) -> u32 {
    max_kept.div_ceil(SPARSE_SB) + 1
}

/// Floats of sparse-reader workspace.
pub fn sparse_workspace(ntok: u32, heads: u32, max_splits: u32) -> usize {
    ntok as usize * (heads * max_splits * (Q4_HD + 2)) as usize
}

pub struct Qwen4Ops {
    add: Function,
    copy_chunks: Function,
    mul_sigmoid: Function,
    embed_streams: Function,
    rms_groups: Function,
    hc_mix: Function,
    /// Q4-14e: `astral_q4_hc_mix_tiled` and whether prefill launches use it ([`Qwen4Ops::set_hc_tile`]).
    hc_mix_tiled: Function,
    hc_tile: bool,
    /// Q4-21: the P1 mix's first and last launches ([`Qwen4Ops::hc_prep`], [`Qwen4Ops::hc_comb`]).
    hc_prep: Function,
    hc_comb: Function,
    /// Q4-21: [`Qwen4Ops::div_u32`].
    div_u32: Function,
    hc_inject: Function,
    fp8_rows: Function,
    ple_gate: Function,
    ple_conv: Function,
    ple_conv_state: Function,
    gated_norm: Function,
    idx_store: Function,
    idx_blocks: Function,
    idx_score: Function,
    /// M4-B: `astral_q4_idx_score_rt` and whether `idx_select` uses it ([`Qwen4Ops::set_idx_rows`]).
    idx_score_rt: Function,
    idx_rows: bool,
    /// Q4-21: `astral_q4_idx_score_mma` and whether launches of more than 16 tokens score through it (`ASTRAL_Q4_IDX_MMA=1`, opt-in).
    idx_score_mma: Function,
    idx_mma: bool,
    /// Q4-21: `astral_q4_idx_score_mma2` (128 block keys per block, the same bits) and whether `idx_select` scores through it in
    /// place of `astral_q4_idx_score_mma` (`ASTRAL_Q4_IDX_MMA2=1`, opt-in; [`Qwen4Ops::set_idx_mma2`]).
    idx_score_mma2: Function,
    idx_mma2: bool,
    /// Q4-21: `astral_q4_idx_score_mma_pf` (the next head's queries loaded during this head's products, the same bits) and whether
    /// `idx_select` scores through it in place of `astral_q4_idx_score_mma` (`ASTRAL_Q4_IDX_PF=1`, opt-in; [`Qwen4Ops::set_idx_pf`]).
    idx_score_mma_pf: Function,
    idx_pf: bool,
    /// L4: `astral_q4_idx_score_mma3` (each warp's query fragments in registers, no barrier between the heads, the same bits) and
    /// whether `idx_select` scores through it in place of `astral_q4_idx_score_mma` (`ASTRAL_Q4_IDX_MMA3=1`, opt-in;
    /// [`Qwen4Ops::set_idx_mma3`]).
    idx_score_mma3: Function,
    idx_mma3: bool,
    /// L4 (v3.0.448, B class): block keys stored as f16 (`ASTRAL_Q4_IDX_K16=1`, opt-in; [`Qwen4Ops::set_idx_k16`]) for indexers of
    /// 128-value keys and 1, 2 or 4 heads: `astral_q4_idx_blocks16` writes them, `astral_q4_idx_score_rt16` / `_mma16` read them.
    /// The block key buffer keeps its f32 length; the f16 keys take its first half.
    idx_blocks16: Function,
    idx_score_rt16: Function,
    idx_score_mma16: Function,
    idx_k16: bool,
    idx_topk: Function,
    /// Q4-21: `astral_q4_idx_topk2` (the same output, warp-aggregated histograms) and whether `idx_select` uses it
    /// (`ASTRAL_Q4_TOPK2=1`, opt-in; [`Qwen4Ops::set_topk2`]).
    idx_topk2: Function,
    topk2: bool,
    /// Q4-21: `astral_q4_idx_topk3` (the same output: 4 scores per thread, the selected bin's keys in shared memory for the last
    /// two passes) and whether `idx_select` uses it (`ASTRAL_Q4_TOPK3=1`, opt-in, before topk2; [`Qwen4Ops::set_topk3`]).
    idx_topk3: Function,
    topk3: bool,
    /// L4: `astral_q4_idx_topk4` (the same output from two reads of the row when the selected 13-bit bin fits shared memory) and
    /// whether `idx_select` uses it in place of topk3 (`ASTRAL_Q4_TOPK4=1`, opt-in, with TOPK3; [`Qwen4Ops::set_topk4`]).
    idx_topk4: Function,
    topk4: bool,
    /// L4: `astral_q4_idx_topk5` (topk4 that first bounds the K-th largest key from a sample of the row; the same output) and whether
    /// `idx_select` uses it in place of topk3 / topk4 (`ASTRAL_Q4_TOPK5=1`, opt-in, with TOPK3; [`Qwen4Ops::set_topk5`]).
    idx_topk5: Function,
    topk5: bool,
    /// Q4-21 (`ASTRAL_Q4_TOPK_SEG=1`, with TOPK3): `astral_q4_idx_topk_seg` + `_merge`, the kept blocks of small groups (decode,
    /// verify) from per-segment top K and a merge (the same output); [`Qwen4Ops::set_topk_seg`].
    idx_topk_seg: Function,
    idx_topk_merge: Function,
    topk_seg: bool,
    /// Q4-21 (`ASTRAL_Q4_IDX_G=1`, opt-in; [`Qwen4Ops::set_idx_g`]): `idx_select` scores and selects in groups of a multiple of
    /// [`IDX_G`] queries (the score buffer's rows rounded down, when it holds at least that many): whole 64-row score tiles and
    /// whole waves of the one-block-per-SM top-k (162 rows at 204,800: two waves, the second of 34 blocks). Every query's
    /// scores and kept blocks are those of one pass, so the output is the same.
    idx_g: bool,
    attn_sparse: Function,
    attn_sparse_merge: Function,
    /// Q4-17b: FP8 QSA K / V (`astral_q4_attn_prep8`, `astral_q4_attn_sparse8`).
    attn_prep8: Function,
    attn_sparse8: Function,
    /// M4-D: `astral_q4_attn_sparse8_g` and whether `attn_sparse8` uses it ([`Qwen4Ops::set_sparse_group`]).
    attn_sparse8_g: Function,
    sparse_group: bool,
    /// Q4-21: `astral_q4_attn_sparse8_mma` and whether launches of more than 16 tokens take it (`ASTRAL_Q4_ATTN_MMA=1`, opt-in).
    attn_sparse8_mma: Function,
    attn_mma: bool,
    /// Q4-21: `astral_q4_attn_sparse8_mma_g`, `astral_q4_attn_sparse_merge_g` and the splits per block they take on
    /// the tensor-core path (`ASTRAL_Q4_ATTN_NS`, 1 = off).
    attn_sparse8_mma_g: Function,
    /// Q4-21 (`ASTRAL_Q4_ATTN_KV1=1`): `astral_q4_attn_sparse8_mma_g1`, _g with one shared K / V buffer (four blocks per SM; same bits).
    attn_sparse8_mma_g1: Function,
    attn_kv1: bool,
    /// Q4-21 (`ASTRAL_Q4_ATTN_VT=1`, with ATTN_KV1): `astral_q4_attn_sparse8_mma_g1t`, _g1 with the query fragments in registers and
    /// V transposed in registers (same bits).
    attn_sparse8_mma_g1t: Function,
    /// `ASTRAL_Q4_ATTN_VT=2`: `astral_q4_attn_sparse8_mma_g1p`, _g1t with the V loads issued before QK (same bits).
    attn_sparse8_mma_g1p: Function,
    /// `ASTRAL_Q4_ATTN_VT=3`: `astral_q4_attn_sparse8_mma_g1u`, _g1t with K dims / V slots permuted in shared memory for 32-bit
    /// fragment loads (same bits).
    attn_sparse8_mma_g1u: Function,
    /// Diagnostic only (`attn_vt` 8 / 9, never set from the environment): `_g1u_dq` / `_g1u_dp`, g1u without QK / PV (wrong results).
    attn_sparse8_mma_g1u_diag: [Function; 2],
    attn_vt: u8,
    attn_sparse_merge_g: Function,
    attn_ns: u32,
    router: Function,
    rep_rows: Function,
    swiglu: Function,
    moe_combine: Function,
    rms_match: Function,
    loop_entry: Function,
    loop_mix: Function,
    copy_cols: Function,
    draft_attn: Function,
    /// L1 (v3.0.422, `ASTRAL_Q4_DRAFT_ATTN2=1`): `astral_q4d_attn_part` + `_merge` ([`Qwen4Ops::draft_attn_split`]), and the
    /// draft's candidate remap ([`Qwen4Ops::draft_remap`]).
    draft_attn_part: Function,
    draft_attn_merge: Function,
    draft_remap: Function,
    draft_attn2: bool,
    argmax_rows: Function,
    /// Q4-21 (`ASTRAL_Q4_ARGMAX_MB=1`): `astral_q4_argmax_part` + `_fin`, the greedy choice over ARGMAX_MB_P blocks per row
    /// (the same choice) when [`Qwen4Ops::argmax_rows_mb`] is given a partials buffer.
    argmax_part: Function,
    argmax_fin: Function,
    /// Q4-21 (`ASTRAL_Q4_GPU_SAMPLE`): `astral_q4_sample_cand`, a sampled row's candidates ([`Qwen4Ops::sample_cand`]).
    sample_cand: Function,
    /// S4-a (`ASTRAL_Q4_SAMPLE_SEL`): `astral_q4_sel_{max,count,pass,thresh,emit}` ([`Qwen4Ops::sample_sel`]).
    sel_max: Function,
    sel_count: Function,
    sel_pass: Function,
    sel_thresh: Function,
    sel_emit: Function,
    argmax_mb: bool,
    read_ahead: Function,
    /// Q4-19: `astral_q4_rms_groups_2048`, `astral_q4_hc_mix_s4r256`, `astral_q4_router_r{4,8,16}` and whether
    /// decode launches use them (`ASTRAL_Q4_FAST_SMALL=1`; the same bits).
    rms_groups_2048: Function,
    /// Q4-21: `astral_q4_hc_inject_rms_2048` ([`Qwen4Ops::hc_inject_rms`]).
    hc_inject_rms_2048: Function,
    /// Q4-21 (`ASTRAL_Q4_HC_LAZY`): `astral_q4_hc_inject_inv_2048` ([`Qwen4Ops::hc_inject_inv`]).
    hc_inject_inv_2048: Function,
    /// Q4-21 (`ASTRAL_Q4_COMB_INJ`): `astral_q4_moe_combine_inject_inv_2048` ([`Qwen4Ops::moe_combine_inject_inv`]).
    moe_combine_inject_inv_2048: Function,
    /// L4 (`ASTRAL_Q4_PF_BF16S` / `ASTRAL_Q4_PF_F16S`): the forms on 16-bit residual streams of embed_streams, rms_groups_2048,
    /// ple_gate, add, hc_inject, hc_inject_inv_2048 and moe_combine_inject_inv_2048, `[_b (BF16), _h (f16)]` (taken by the wrappers below
    /// when the stream buffer holds u16, in the format of [`Qwen4Ops::set_stream_f16`]).
    embed_streams_b: [Function; 2],
    rms_groups_2048_b: [Function; 2],
    ple_gate_b: [Function; 2],
    add_b: [Function; 2],
    hc_inject_b: [Function; 2],
    hc_inject_inv_2048_b: [Function; 2],
    moe_combine_inject_inv_2048_b: [Function; 2],
    /// L4 (`ASTRAL_Q4_PF_Y16`): with y in f16 (u16): `astral_q4_moe_combine_inject_inv_2048_hy` (f16 streams) and
    /// `astral_q4_moe_combine_y16`.
    moe_combine_inject_inv_2048_hy: Function,
    moe_combine_y16: Function,
    stream_f16: bool,
    /// Q4-21 (`ASTRAL_Q4_PREQ`): `astral_q4_gated_norm_q8` / `astral_q4_mul_sigmoid_q8`, quantising into the next GEMM's activations.
    gated_norm_q8: Function,
    mul_sigmoid_q8: Function,
    hc_mix_s4r256: Function,
    /// L1 (v3.0.421, `ASTRAL_Q4_HC_MIX_MT=1`, with fast_small): `astral_q4_hc_mix_s4r256_mt`, up to 8 tokens a block (the same bits).
    hc_mix_s4r256_mt: Function,
    /// L4 (v3.0.444, B class, `ASTRAL_Q4_HC_MIX_TC=m`): `astral_q4_hc_mix_s4r256_tc` for more than m and at most 8 tokens.
    hc_mix_s4r256_tc: Function,
    hc_mix_tc_min: u32,
    hc_mix_mt: bool,
    router_r: [Function; 3],
    fast_small: bool,
    /// L1 (v3.0.425, `ASTRAL_Q4_ROUTER_FUSE=1`, with fast_small): `astral_q4_router_fused_r{4,8,16}`; [`Qwen4Ops::router_fused`].
    /// `=2` (router_sel): `astral_q4_router_fused_x{4,8,16}`, the picks by warp reductions (the same ids and weights).
    router_fused: [Function; 6],
    router_fuse: bool,
    router_sel: bool,
}

/// Q4-17R: spans per [`Qwen4Ops::read_ahead`] launch (`Q4_AHEAD_SPANS`).
pub const AHEAD_SPANS: usize = 16;

/// Q4-17R: the 128-byte-line spans of one read-ahead launch (`Q4AheadSpans`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AheadSpans {
    data: [u64; AHEAD_SPANS],
    lines: [i64; AHEAD_SPANS],
}

impl AheadSpans {
    /// Sets span `i`.
    pub fn set(&mut self, i: usize, s: AheadSpan) {
        (self.data[i], self.lines[i]) = (s.first, s.lines);
    }
}

/// The whole 128-byte lines of a device buffer: the only way to a span, so that none points outside an allocation.
#[derive(Clone, Copy)]
pub struct AheadSpan {
    first: u64,
    lines: i64,
}

impl AheadSpan {
    /// None when `b` holds no whole line.
    pub fn of<T: DeviceCopy>(b: &DeviceBuffer<T>) -> Option<Self> {
        let (first, end) = (b.device_ptr().next_multiple_of(128), (b.device_ptr() + b.bytes() as u64) / 128 * 128);
        (end > first).then(|| Self { first, lines: ((end - first) / 128) as i64 })
    }

    pub fn bytes(self) -> usize {
        self.lines as usize * 128
    }
}

fn grid1(n: u64) -> u32 {
    (n.div_ceil(256) as u32).clamp(1, 4096)
}

impl Qwen4Ops {
    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        let f = |n: &str| reg.function("qwen4", n);
        let mut q = Self {
            add: f("astral_q4_add")?,
            copy_chunks: f("astral_q4_copy_chunks")?,
            mul_sigmoid: f("astral_q4_mul_sigmoid")?,
            embed_streams: f("astral_q4_embed_streams")?,
            rms_groups: f("astral_q4_rms_groups")?,
            hc_mix: f("astral_q4_hc_mix")?,
            hc_mix_tiled: f("astral_q4_hc_mix_tiled")?,
            hc_tile: true,
            hc_prep: f("astral_q4_hc_prep")?,
            div_u32: f("astral_q4_div_u32")?,
            hc_comb: f("astral_q4_hc_comb")?,
            hc_inject: f("astral_q4_hc_inject")?,
            fp8_rows: f("astral_q4_fp8_rows")?,
            ple_gate: f("astral_q4_ple_gate")?,
            ple_conv: f("astral_q4_ple_conv")?,
            ple_conv_state: f("astral_q4_ple_conv_state")?,
            gated_norm: f("astral_q4_gated_norm")?,
            idx_store: f("astral_q4_idx_store")?,
            idx_blocks: f("astral_q4_idx_blocks")?,
            idx_score: f("astral_q4_idx_score")?,
            idx_score_rt: f("astral_q4_idx_score_rt")?,
            idx_score_mma: f("astral_q4_idx_score_mma")?,
            idx_mma: false,
            idx_score_mma2: {
                let x = f("astral_q4_idx_score_mma2")?;
                x.set_max_dynamic_shared(IDXM2_SMEM)?;
                x
            },
            idx_mma2: false,
            idx_score_mma_pf: f("astral_q4_idx_score_mma_pf")?,
            idx_score_mma3: f("astral_q4_idx_score_mma3")?,
            idx_mma3: false,
            idx_blocks16: f("astral_q4_idx_blocks16")?,
            idx_score_rt16: f("astral_q4_idx_score_rt16")?,
            idx_score_mma16: f("astral_q4_idx_score_mma16")?,
            idx_k16: false,
            idx_pf: false,
            idx_rows: true,
            idx_topk: f("astral_q4_idx_topk")?,
            idx_topk2: f("astral_q4_idx_topk2")?,
            topk2: false,
            idx_topk3: f("astral_q4_idx_topk3")?,
            topk3: false,
            idx_topk4: {
                let x = f("astral_q4_idx_topk4")?;
                x.set_max_dynamic_shared(TOPK4_SMEM)?;
                x
            },
            topk4: false,
            idx_topk5: {
                let x = f("astral_q4_idx_topk5")?;
                x.set_max_dynamic_shared(TOPK4_SMEM)?;
                x
            },
            topk5: false,
            idx_topk_seg: f("astral_q4_idx_topk_seg")?,
            idx_topk_merge: {
                let x = f("astral_q4_idx_topk_merge")?;
                x.set_max_dynamic_shared(TOPK_SEG_CAP * 8)?;
                x
            },
            topk_seg: false,
            idx_g: false,
            attn_sparse: f("astral_q4_attn_sparse")?,
            attn_sparse_merge: f("astral_q4_attn_sparse_merge")?,
            attn_prep8: f("astral_q4_attn_prep8")?,
            attn_sparse8: f("astral_q4_attn_sparse8")?,
            attn_sparse8_g: f("astral_q4_attn_sparse8_g")?,
            sparse_group: true,
            attn_sparse8_mma: f("astral_q4_attn_sparse8_mma")?,
            attn_mma: false,
            attn_sparse8_mma_g: f("astral_q4_attn_sparse8_mma_g")?,
            attn_sparse8_mma_g1: f("astral_q4_attn_sparse8_mma_g1")?,
            attn_kv1: matches!(astral_core::settings::var("ASTRAL_Q4_ATTN_KV1").as_deref(), Ok("1")),
            attn_sparse8_mma_g1t: f("astral_q4_attn_sparse8_mma_g1t")?,
            attn_sparse8_mma_g1p: f("astral_q4_attn_sparse8_mma_g1p")?,
            attn_sparse8_mma_g1u: f("astral_q4_attn_sparse8_mma_g1u")?,
            attn_sparse8_mma_g1u_diag: [f("astral_q4_attn_sparse8_mma_g1u_dq")?, f("astral_q4_attn_sparse8_mma_g1u_dp")?],
            attn_vt: match astral_core::settings::var("ASTRAL_Q4_ATTN_VT").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                Ok("3") => 3,
                _ => 0,
            },
            attn_sparse_merge_g: f("astral_q4_attn_sparse_merge_g")?,
            attn_ns: 1,
            router: f("astral_q4_router")?,
            rep_rows: f("astral_q4_rep_rows")?,
            swiglu: f("astral_q4_swiglu")?,
            moe_combine: f("astral_q4_moe_combine")?,
            rms_match: f("astral_q4_rms_match")?,
            loop_entry: f("astral_q4_loop_entry")?,
            loop_mix: f("astral_q4_loop_mix")?,
            copy_cols: f("astral_q4_copy_cols")?,
            draft_attn: f("astral_q4d_attn")?,
            draft_attn_part: f("astral_q4d_attn_part")?,
            draft_attn_merge: f("astral_q4d_attn_merge")?,
            draft_remap: f("astral_q4d_remap")?,
            draft_attn2: matches!(astral_core::settings::var("ASTRAL_Q4_DRAFT_ATTN2").as_deref(), Ok("1")),
            argmax_rows: f("astral_q4_argmax_rows")?,
            argmax_part: f("astral_q4_argmax_part")?,
            argmax_fin: f("astral_q4_argmax_fin")?,
            sample_cand: f("astral_q4_sample_cand")?,
            sel_max: f("astral_q4_sel_max")?,
            sel_count: f("astral_q4_sel_count")?,
            sel_pass: f("astral_q4_sel_pass")?,
            sel_thresh: f("astral_q4_sel_thresh")?,
            sel_emit: f("astral_q4_sel_emit")?,
            argmax_mb: false,
            read_ahead: f("astral_q4_read_ahead")?,
            rms_groups_2048: f("astral_q4_rms_groups_2048")?,
            hc_inject_rms_2048: f("astral_q4_hc_inject_rms_2048")?,
            hc_inject_inv_2048: f("astral_q4_hc_inject_inv_2048")?,
            moe_combine_inject_inv_2048: f("astral_q4_moe_combine_inject_inv_2048")?,
            embed_streams_b: [f("astral_q4_embed_streams_b")?, f("astral_q4_embed_streams_h")?],
            rms_groups_2048_b: [f("astral_q4_rms_groups_2048_b")?, f("astral_q4_rms_groups_2048_h")?],
            ple_gate_b: [f("astral_q4_ple_gate_b")?, f("astral_q4_ple_gate_h")?],
            add_b: [f("astral_q4_add_b")?, f("astral_q4_add_h")?],
            hc_inject_b: [f("astral_q4_hc_inject_b")?, f("astral_q4_hc_inject_h")?],
            hc_inject_inv_2048_b: [f("astral_q4_hc_inject_inv_2048_b")?, f("astral_q4_hc_inject_inv_2048_h")?],
            moe_combine_inject_inv_2048_b: [f("astral_q4_moe_combine_inject_inv_2048_b")?, f("astral_q4_moe_combine_inject_inv_2048_h")?],
            moe_combine_inject_inv_2048_hy: f("astral_q4_moe_combine_inject_inv_2048_hy")?,
            moe_combine_y16: f("astral_q4_moe_combine_y16")?,
            stream_f16: matches!(astral_core::settings::var("ASTRAL_Q4_PF_F16S").as_deref(), Ok("1")),
            gated_norm_q8: f("astral_q4_gated_norm_q8")?,
            mul_sigmoid_q8: f("astral_q4_mul_sigmoid_q8")?,
            hc_mix_s4r256: f("astral_q4_hc_mix_s4r256")?,
            hc_mix_s4r256_mt: f("astral_q4_hc_mix_s4r256_mt")?,
            hc_mix_s4r256_tc: f("astral_q4_hc_mix_s4r256_tc")?,
            hc_mix_tc_min: astral_core::settings::var("ASTRAL_Q4_HC_MIX_TC").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            hc_mix_mt: matches!(astral_core::settings::var("ASTRAL_Q4_HC_MIX_MT").as_deref(), Ok("1")),
            router_r: [f("astral_q4_router_r4")?, f("astral_q4_router_r8")?, f("astral_q4_router_r16")?],
            fast_small: false,
            router_fused: [
                f("astral_q4_router_fused_r4")?,
                f("astral_q4_router_fused_r8")?,
                f("astral_q4_router_fused_r16")?,
                f("astral_q4_router_fused_x4")?,
                f("astral_q4_router_fused_x8")?,
                f("astral_q4_router_fused_x16")?,
            ],
            router_fuse: false,
            router_sel: false,
        };
        // L1 (v3.0.425, default off): ASTRAL_Q4_ROUTER_FUSE=1 (with ASTRAL_Q4_FAST_SMALL=1) lets the session run the router of up to
        // 8 tokens as one launch (Qwen4Ops::router_fused, the same bits); =2 also picks the top k by warp reductions (the same bits).
        match astral_core::settings::var_os("ASTRAL_Q4_ROUTER_FUSE") {
            None => {}
            Some(v) if v == "1" => q.router_fuse = true,
            Some(v) if v == "2" => (q.router_fuse, q.router_sel) = (true, true),
            Some(v) if v == "0" => q.router_fuse = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_ROUTER_FUSE={}: want 0, 1 or 2", v.to_string_lossy()))),
        }
        // Q4-19 (default off): ASTRAL_Q4_FAST_SMALL=1 runs rms_groups (group 2048), hc_mix (4 streams, lowrank 256,
        // untiled) and the router (128, 256 or 512 experts) through kernels that load ahead (the same bits).
        match astral_core::settings::var_os("ASTRAL_Q4_FAST_SMALL") {
            None => {}
            Some(v) if v == "1" => q.fast_small = true,
            Some(v) if v == "0" => q.fast_small = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_FAST_SMALL={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-14e (default on): ASTRAL_HC_TILE=0 keeps astral_q4_hc_mix for every launch.
        match astral_core::settings::var_os("ASTRAL_HC_TILE") {
            None => {}
            Some(v) if v == "1" => q.hc_tile = true,
            Some(v) if v == "0" => q.hc_tile = false,
            Some(v) => return Err(invalid(format!("ASTRAL_HC_TILE={}: want 0 or 1", v.to_string_lossy()))),
        }
        // M4-B (default on): ASTRAL_Q4_IDX_ROWS=0 keeps astral_q4_idx_score for every launch.
        match astral_core::settings::var_os("ASTRAL_Q4_IDX_ROWS") {
            None => {}
            Some(v) if v == "1" => q.idx_rows = true,
            Some(v) if v == "0" => q.idx_rows = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_IDX_ROWS={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default off, P1): ASTRAL_Q4_IDX_MMA=1 scores prefill launches' indexer queries on tensor cores.
        match astral_core::settings::var_os("ASTRAL_Q4_IDX_MMA") {
            None => {}
            Some(v) if v == "1" => q.idx_mma = true,
            Some(v) if v == "0" => q.idx_mma = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_IDX_MMA={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default off): ASTRAL_Q4_TOPK2=1 selects the kept blocks with astral_q4_idx_topk2 (the same output).
        match astral_core::settings::var_os("ASTRAL_Q4_TOPK2") {
            None => {}
            Some(v) if v == "1" => q.topk2 = true,
            Some(v) if v == "0" => q.topk2 = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_TOPK2={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default off): ASTRAL_Q4_IDX_MMA2=1 scores 128 block keys per block (with IDX_MMA; the same bits).
        match astral_core::settings::var_os("ASTRAL_Q4_IDX_MMA2") {
            None => {}
            Some(v) if v == "1" => q.idx_mma2 = true,
            Some(v) if v == "0" => q.idx_mma2 = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_IDX_MMA2={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default off): ASTRAL_Q4_IDX_PF=1 prefetches the next head's queries in the tensor-core scores (the same bits).
        match astral_core::settings::var_os("ASTRAL_Q4_IDX_PF") {
            None => {}
            Some(v) if v == "1" => q.idx_pf = true,
            Some(v) if v == "0" => q.idx_pf = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_IDX_PF={}: want 0 or 1", v.to_string_lossy()))),
        }
        // L4 (default off): ASTRAL_Q4_IDX_MMA3=1 scores with the query fragments in registers (the same bits).
        match astral_core::settings::var_os("ASTRAL_Q4_IDX_MMA3") {
            None => {}
            Some(v) if v == "1" => q.idx_mma3 = true,
            Some(v) if v == "0" => q.idx_mma3 = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_IDX_MMA3={}: want 0 or 1", v.to_string_lossy()))),
        }
        // L4 (default off, B class): ASTRAL_Q4_IDX_K16=1 stores the indexer's block keys as f16 (see `idx_k16`).
        match astral_core::settings::var_os("ASTRAL_Q4_IDX_K16") {
            None => {}
            Some(v) if v == "1" => q.idx_k16 = true,
            Some(v) if v == "0" => q.idx_k16 = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_IDX_K16={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default off): ASTRAL_Q4_TOPK3=1 selects the kept blocks with astral_q4_idx_topk3 (the same output).
        match astral_core::settings::var_os("ASTRAL_Q4_TOPK3") {
            None => {}
            Some(v) if v == "1" => q.topk3 = true,
            Some(v) if v == "0" => q.topk3 = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_TOPK3={}: want 0 or 1", v.to_string_lossy()))),
        }
        // L4 (default off): ASTRAL_Q4_TOPK5=1 (with TOPK3) selects them with astral_q4_idx_topk5 (the same output).
        match astral_core::settings::var_os("ASTRAL_Q4_TOPK5") {
            None => {}
            Some(v) if v == "1" => q.topk5 = true,
            Some(v) if v == "0" => q.topk5 = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_TOPK5={}: want 0 or 1", v.to_string_lossy()))),
        }
        // L4 (default off): ASTRAL_Q4_TOPK4=1 (with TOPK3) selects them with astral_q4_idx_topk4 (the same output).
        match astral_core::settings::var_os("ASTRAL_Q4_TOPK4") {
            None => {}
            Some(v) if v == "1" => q.topk4 = true,
            Some(v) if v == "0" => q.topk4 = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_TOPK4={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default off): ASTRAL_Q4_ARGMAX_MB=1 picks the greedy choice over many blocks per row (the same choice).
        match astral_core::settings::var_os("ASTRAL_Q4_ARGMAX_MB") {
            None => {}
            Some(v) if v == "1" => q.argmax_mb = true,
            Some(v) if v == "0" => q.argmax_mb = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_ARGMAX_MB={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default off): ASTRAL_Q4_TOPK_SEG=1 selects small groups' kept blocks in segments and a merge (the same output).
        match astral_core::settings::var_os("ASTRAL_Q4_TOPK_SEG") {
            None => {}
            Some(v) if v == "1" => q.topk_seg = true,
            Some(v) if v == "0" => q.topk_seg = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_TOPK_SEG={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default off): ASTRAL_Q4_IDX_G=1 scores and selects in groups of a multiple of IDX_G queries (the same output).
        match astral_core::settings::var_os("ASTRAL_Q4_IDX_G") {
            None => {}
            Some(v) if v == "1" => q.idx_g = true,
            Some(v) if v == "0" => q.idx_g = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_IDX_G={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default off, P1): ASTRAL_Q4_ATTN_MMA=1 runs prefill launches of the sparse attention on tensor cores.
        match astral_core::settings::var_os("ASTRAL_Q4_ATTN_MMA") {
            None => {}
            Some(v) if v == "1" => q.attn_mma = true,
            Some(v) if v == "0" => q.attn_mma = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_ATTN_MMA={}: want 0 or 1", v.to_string_lossy()))),
        }
        // Q4-21 (default 1 = off, P1): ASTRAL_Q4_ATTN_NS=n lets each tensor-core block take n consecutive splits.
        if let Some(v) = astral_core::settings::var_os("ASTRAL_Q4_ATTN_NS") {
            match v.to_str().and_then(|s| s.parse::<u32>().ok()) {
                Some(n @ 1..=64) => q.attn_ns = n,
                _ => return Err(invalid(format!("ASTRAL_Q4_ATTN_NS={}: want 1 to 64", v.to_string_lossy()))),
            }
        }
        // M4-D (default on): ASTRAL_Q4_SPARSE_G=0 keeps astral_q4_attn_sparse8 for every launch.
        match astral_core::settings::var_os("ASTRAL_Q4_SPARSE_G") {
            None => {}
            Some(v) if v == "1" => q.sparse_group = true,
            Some(v) if v == "0" => q.sparse_group = false,
            Some(v) => return Err(invalid(format!("ASTRAL_Q4_SPARSE_G={}: want 0 or 1", v.to_string_lossy()))),
        }
        Ok(q)
    }

    /// Q4-21: the tensor-core sparse attention (`on`) and its splits per block (`ns`, 1 = one split per block).
    pub fn set_attn_kv1(&mut self, on: bool) {
        self.attn_kv1 = on;
    }

    /// Q4-21: with ATTN_KV1, `vt` 1 takes `astral_q4_attn_sparse8_mma_g1t`, 2 `_g1p` and 3 `_g1u` (0: _g1).
    pub fn set_attn_vt(&mut self, vt: u8) {
        self.attn_vt = vt;
    }

    pub fn set_attn_mma(&mut self, on: bool, ns: u32) {
        self.attn_mma = on;
        self.attn_ns = ns.clamp(1, 64);
    }

    /// M4-D: with `on` (the default; `ASTRAL_Q4_SPARSE_G=0` turns it off) [`Qwen4Ops::attn_sparse8`] runs launches of
    /// more than [`SPARSE_G_MIN_T`] tokens with at most [`SPARSE_HG`] heads per KV head and c at most 4 through
    /// `astral_q4_attn_sparse8_g` (the same bits).
    pub fn set_sparse_group(&mut self, on: bool) {
        self.sparse_group = on;
    }

    /// M4-B: with `on` (the default; `ASTRAL_Q4_IDX_ROWS=0` turns it off) [`Qwen4Ops::idx_select`] scores through
    /// `astral_q4_idx_score_rt` (the same bits) for index keys of 128 and 1, 2 or 4 index heads.
    pub fn set_idx_rows(&mut self, on: bool) {
        self.idx_rows = on;
    }

    /// Q4-21: with `on` [`Qwen4Ops::idx_select`] selects through `astral_q4_idx_topk2` (the same kept blocks and counts).
    pub fn set_topk2(&mut self, on: bool) {
        self.topk2 = on;
    }

    /// Q4-21: with `on` [`Qwen4Ops::idx_select`] selects through `astral_q4_idx_topk3` (the same kept blocks and counts).
    pub fn set_topk3(&mut self, on: bool) {
        self.topk3 = on;
    }

    /// L4: with `on` (and topk3) [`Qwen4Ops::idx_select`] selects through `astral_q4_idx_topk4` (the same kept blocks and counts)
    /// where it would take `astral_q4_idx_topk3`.
    pub fn set_topk4(&mut self, on: bool) {
        self.topk4 = on;
    }

    /// L4: with `on` (and topk3) [`Qwen4Ops::idx_select`] selects through `astral_q4_idx_topk5` (the same kept blocks and counts)
    /// where it would take `astral_q4_idx_topk3` or topk4.
    pub fn set_topk5(&mut self, on: bool) {
        self.topk5 = on;
    }

    /// Q4-21: with `on` (and topk3) [`Qwen4Ops::idx_select`] selects the kept blocks of groups of up to `TOPK_SEG_ROWS` queries
    /// by `astral_q4_idx_topk_seg` and `_merge` (the same kept blocks and counts).
    pub fn set_topk_seg(&mut self, on: bool) {
        self.topk_seg = on;
    }

    /// Q4-21: with `on` (and [`Qwen4Ops::set_idx_mma`]) [`Qwen4Ops::idx_select`] scores through `astral_q4_idx_score_mma2`.
    pub fn set_idx_mma2(&mut self, on: bool) {
        self.idx_mma2 = on;
    }

    /// Q4-21: with `on` (and [`Qwen4Ops::set_idx_mma`], without mma2) [`Qwen4Ops::idx_select`] scores through
    /// `astral_q4_idx_score_mma_pf`.
    pub fn set_idx_pf(&mut self, on: bool) {
        self.idx_pf = on;
    }

    /// L4: with `on` (and [`Qwen4Ops::set_idx_mma`], not mma2) [`Qwen4Ops::idx_select`] scores through `astral_q4_idx_score_mma3`.
    pub fn set_idx_mma3(&mut self, on: bool) {
        self.idx_mma3 = on;
    }

    /// L4 (v3.0.448): with `on` [`Qwen4Ops::idx_prep`] stores block keys as f16 and [`Qwen4Ops::idx_select`] reads them so, for
    /// 128-value keys and 1, 2 or 4 heads. Set it before a session's first launch: the stored keys follow it.
    pub fn set_idx_k16(&mut self, on: bool) {
        self.idx_k16 = on;
    }

    /// L4 (v3.0.448): whether block keys of this indexer shape are f16 (`ASTRAL_Q4_IDX_K16`); independent of the other score
    /// switches, so writer and readers always agree.
    fn k16(&self, ih: u32, idim: u32) -> bool {
        self.idx_k16 && idim == 128 && matches!(ih, 1 | 2 | 4)
    }

    /// Q4-21: with `on` [`Qwen4Ops::idx_select`] scores launches of more than 16 tokens through `astral_q4_idx_score_mma`.
    pub fn set_idx_mma(&mut self, on: bool) {
        self.idx_mma = on;
    }

    /// Q4-21: with `on` [`Qwen4Ops::idx_select`] runs groups of a multiple of [`IDX_G`] queries (the same output).
    pub fn set_idx_g(&mut self, on: bool) {
        self.idx_g = on;
    }

    /// Q4-14e: with `on` (the default; `ASTRAL_HC_TILE=0` turns it off) [`Qwen4Ops::hc_mix`] runs launches of more
    /// than [`HC_TILE_MIN_T`] tokens with lowrank at most [`HC_TILE_MAX_R`] and hidden a multiple of 16 through
    /// `astral_q4_hc_mix_tiled` (the same bits).
    pub fn set_hc_tile(&mut self, on: bool) {
        self.hc_tile = on;
    }

    pub fn hc_tile(&self) -> bool {
        self.hc_tile
    }

    fn go(f: &Function, s: &Stream, cfg: LaunchConfig, p: &mut [*mut std::ffi::c_void]) -> Result<()> {
        // SAFETY: every caller builds `p` to match the kernel's C signature in qwen4.cu and checks
        // buffer sizes first; device-side positions are clamped by the kernels.
        unsafe { f.launch(cfg, s, p) }
    }

    fn cfg(grid: (u32, u32, u32), block: u32, smem: u32) -> LaunchConfig {
        LaunchConfig { grid, block: (block, 1, 1), shared_mem_bytes: smem }
    }

    /// Q4-17R: reads the first `count` spans of `s` into L2 on `stream` with `grid` blocks of 128
    /// threads; `turn` is the lanes' shared word, `id` this launch's number. Every span must be
    /// 128-byte aligned and lie inside a live allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn read_ahead(&self, stream: &Stream, s: &AheadSpans, count: usize, turn: &mut impl DevMut<u32>, id: u32, sink: &mut impl DevMut<u32>, grid: u32) -> Result<()> {
        if count == 0 || count > AHEAD_SPANS || grid == 0 || turn.dlen() == 0 || sink.dlen() == 0 {
            return Err(invalid(format!("read_ahead: {count} spans, grid {grid}")));
        }
        if s.data[..count].iter().zip(&s.lines[..count]).any(|(&d, &l)| !d.is_multiple_of(128) || l < 0) {
            return Err(invalid("read_ahead: unaligned span".into()));
        }
        let (mut ps, mut pc, mut pt, mut pi, mut pk) = (*s, count as i32, turn.dptr(), id, sink.dptr());
        let mut p = [param(&mut ps), param(&mut pc), param(&mut pt), param(&mut pi), param(&mut pk)];
        Self::go(&self.read_ahead, stream, Self::cfg((grid, 1, 1), 128, 0), &mut p)
    }

    /// `x += y` over `n` floats (L4: `x` 16-bit streams, rounded to nearest even, when it holds u16).
    pub fn add<T: DeviceCopy>(&self, s: &Stream, x: &mut impl DevMut<T>, y: &impl Dev<f32>, n: usize) -> Result<()> {
        let xb = bf16_streams::<T>("add")?;
        need("add x", x.dlen(), n)?;
        need("add y", y.dlen(), n)?;
        let (mut px, mut py, mut nn) = (x.dptr(), y.dptr(), n as u64);
        let mut p = [param(&mut px), param(&mut py), param(&mut nn)];
        Self::go(if xb { &self.add_b[usize::from(self.stream_f16)] } else { &self.add }, s, Self::cfg((grid1(n as u64), 1, 1), 256, 0), &mut p)
    }

    /// L4 (`ASTRAL_Q4_SNAP_BATCH=1`): the `n` chunks listed in `desc` (`[n][dst, src, 16-byte units]`, 16-byte aligned), one per block.
    pub fn copy_chunks(&self, s: &Stream, desc: &impl Dev<u64>, n: u32) -> Result<()> {
        need("copy_chunks desc", desc.dlen(), 3 * n as usize)?;
        if n == 0 {
            return Ok(());
        }
        let mut pd = desc.dptr();
        let mut p = [param(&mut pd)];
        Self::go(&self.copy_chunks, s, Self::cfg((n, 1, 1), 256, 0), &mut p)
    }

    /// LQ-R01 `rms_match`: each group of `group` values of `u` (rows `u_stride` apart) rescaled to the
    /// RMS of the same group of `r` (`by_ref_only`: times the RMS of `r` alone), into `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_match(
        &self,
        s: &Stream,
        u: &impl Dev<f32>,
        u_stride: usize,
        r: &impl Dev<f32>,
        r_stride: usize,
        y: &mut impl DevMut<f32>,
        y_stride: usize,
        group: u32,
        groups: u32,
        eps: f32,
        by_ref_only: bool,
        ntok: u32,
    ) -> Result<()> {
        Self::check_match(u.dlen(), u_stride, r.dlen(), r_stride, group, groups, ntok)?;
        need("rms_match y", y.dlen(), (ntok as usize - 1) * y_stride + (group * groups) as usize)?;
        self.rms_match_raw(s, u.dptr(), u_stride, r.dptr(), r_stride, y.dptr(), y_stride, group, groups, eps, by_ref_only, ntok)
    }

    /// [`Qwen4Ops::rms_match`] in place (`y` is `x`, same stride).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_match_in_place(&self, s: &Stream, x: &mut impl DevMut<f32>, x_stride: usize, r: &impl Dev<f32>, r_stride: usize, group: u32, groups: u32, eps: f32, ntok: u32) -> Result<()> {
        Self::check_match(x.dlen(), x_stride, r.dlen(), r_stride, group, groups, ntok)?;
        let p = x.dptr();
        self.rms_match_raw(s, p, x_stride, r.dptr(), r_stride, p, x_stride, group, groups, eps, false, ntok)
    }

    fn check_match(ulen: usize, u_stride: usize, rlen: usize, r_stride: usize, group: u32, groups: u32, ntok: u32) -> Result<()> {
        let width = (group * groups) as usize;
        if ntok == 0 || group == 0 || groups == 0 || u_stride < width || r_stride < width {
            return Err(invalid(format!("qwen4 rms_match: group {group} x {groups}, strides {u_stride}/{r_stride}")));
        }
        need("rms_match u", ulen, (ntok as usize - 1) * u_stride + width)?;
        need("rms_match r", rlen, (ntok as usize - 1) * r_stride + width)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_match_raw(&self, s: &Stream, u: DevicePtr, us: usize, r: DevicePtr, rs: usize, y: DevicePtr, ys: usize, group: u32, groups: u32, eps: f32, by_ref_only: bool, ntok: u32) -> Result<()> {
        let (mut pu, mut us, mut pr, mut rs, mut py, mut ys, mut g, mut e, mut b) = (u, us as u32, r, rs as u32, y, ys as u32, group, eps, u32::from(by_ref_only));
        let mut p = [param(&mut pu), param(&mut us), param(&mut pr), param(&mut rs), param(&mut py), param(&mut ys), param(&mut g), param(&mut e), param(&mut b)];
        Self::go(&self.rms_match, s, Self::cfg((groups, ntok, 1), 256, 0), &mut p)
    }

    /// LQ-R01 workspace entry: `y = a + tgs (sh - a) + tgm d` over `n` floats, the gates (`width`) repeated per row.
    #[allow(clippy::too_many_arguments)]
    pub fn loop_entry(
        &self,
        s: &Stream,
        a: &impl Dev<f32>,
        sh: &impl Dev<f32>,
        d: &impl Dev<f32>,
        tgs: &impl Dev<f32>,
        tgm: &impl Dev<f32>,
        y: &mut impl DevMut<f32>,
        width: usize,
        n: usize,
    ) -> Result<()> {
        if width == 0 || !n.is_multiple_of(width) {
            return Err(invalid(format!("qwen4 loop_entry: {n} values in rows of {width}")));
        }
        for (what, len) in [("a", a.dlen()), ("s_hat", sh.dlen()), ("d", d.dlen()), ("y", y.dlen())] {
            need(what, len, n)?;
        }
        need("tgs", tgs.dlen(), width)?;
        need("tgm", tgm.dlen(), width)?;
        let (mut pa, mut ps, mut pd, mut p1, mut p2, mut py, mut w, mut nn) = (a.dptr(), sh.dptr(), d.dptr(), tgs.dptr(), tgm.dptr(), y.dptr(), width as u32, n as u64);
        let mut p = [param(&mut pa), param(&mut ps), param(&mut pd), param(&mut p1), param(&mut p2), param(&mut py), param(&mut w), param(&mut nn)];
        Self::go(&self.loop_entry, s, Self::cfg((grid1(n as u64), 1, 1), 256, 0), &mut p)
    }

    /// LQ-R01 cross-pass mixer, in place: `x = x + tdk x + tg d` over `n` floats.
    #[allow(clippy::too_many_arguments)]
    pub fn loop_mix(&self, s: &Stream, x: &mut impl DevMut<f32>, d: &impl Dev<f32>, tdk: &impl Dev<f32>, tg: &impl Dev<f32>, width: usize, n: usize) -> Result<()> {
        if width == 0 || !n.is_multiple_of(width) {
            return Err(invalid(format!("qwen4 loop_mix: {n} values in rows of {width}")));
        }
        need("x", x.dlen(), n)?;
        need("d", d.dlen(), n)?;
        need("tdk", tdk.dlen(), width)?;
        need("tg", tg.dlen(), width)?;
        let (mut px, mut pd, mut p1, mut p2, mut w, mut nn) = (x.dptr(), d.dptr(), tdk.dptr(), tg.dptr(), width as u32, n as u64);
        let mut p = [param(&mut px), param(&mut pd), param(&mut p1), param(&mut p2), param(&mut w), param(&mut nn)];
        Self::go(&self.loop_mix, s, Self::cfg((grid1(n as u64), 1, 1), 256, 0), &mut p)
    }

    /// `x *= sigmoid(g)` over `n` floats.
    pub fn mul_sigmoid(&self, s: &Stream, x: &mut impl DevMut<f32>, g: &impl Dev<f32>, n: usize) -> Result<()> {
        need("mul_sigmoid x", x.dlen(), n)?;
        need("mul_sigmoid g", g.dlen(), n)?;
        let (mut px, mut pg, mut nn) = (x.dptr(), g.dptr(), n as u64);
        let mut p = [param(&mut px), param(&mut pg), param(&mut nn)];
        Self::go(&self.mul_sigmoid, s, Self::cfg((grid1(n as u64), 1, 1), 256, 0), &mut p)
    }

    /// BF16 embedding rows `e` (`[t][hidden]`) repeated into `streams` streams of `x`.
    /// L4: 16-bit streams (BF16: a copy of the rows) when `x` holds u16.
    pub fn embed_streams<T: DeviceCopy>(&self, s: &Stream, e: &impl Dev<u16>, x: &mut impl DevMut<T>, hidden: u32, streams: u32, ntok: u32) -> Result<()> {
        let xb = bf16_streams::<T>("embed_streams")?;
        need("embed rows", e.dlen(), (ntok * hidden) as usize)?;
        need("embed streams", x.dlen(), (ntok * streams * hidden) as usize)?;
        let (mut pe, mut px, mut h, mut st) = (e.dptr(), x.dptr(), hidden, streams);
        let mut p = [param(&mut pe), param(&mut px), param(&mut h), param(&mut st)];
        Self::go(if xb { &self.embed_streams_b[usize::from(self.stream_f16)] } else { &self.embed_streams }, s, Self::cfg((hidden.div_ceil(256), ntok, 1), 256, 0), &mut p)
    }

    /// RMSNorm of every `group` values of the first `groups * group` of each row (`x_stride`,
    /// `y_stride` apart), scaled by `w[(column) % w.len()]` (`1 + w` already applied).
    /// L4: `x` 16-bit streams when it holds u16 (only the 2048-wide kernel of `fast_small` has that form).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_groups<T: DeviceCopy>(
        &self,
        s: &Stream,
        x: &impl Dev<T>,
        x_stride: usize,
        w: &impl Dev<f32>,
        y: &mut impl DevMut<f32>,
        y_stride: usize,
        group: u32,
        groups: u32,
        eps: f32,
        ntok: u32,
    ) -> Result<()> {
        let xb = bf16_streams::<T>("rms_groups")?;
        if xb && !(self.fast_small && group == 2048) {
            return Err(invalid(format!("qwen4 rms_groups: 16-bit streams need the 2048-wide kernel (group {group})")));
        }
        let width = (group * groups) as usize;
        if ntok == 0 || group == 0 || groups == 0 || x_stride < width || y_stride < width || w.dlen() == 0 || !width.is_multiple_of(w.dlen()) {
            return Err(invalid(format!("qwen4 rms_groups: group {group} x {groups}, strides {x_stride}/{y_stride}, weight {}", w.dlen())));
        }
        let nt = ntok as usize;
        need("rms x", x.dlen(), (nt - 1) * x_stride + width)?;
        need("rms y", y.dlen(), (nt - 1) * y_stride + width)?;
        let (mut px, mut xs, mut pw, mut wp, mut py, mut ys, mut g, mut e) = (x.dptr(), x_stride as u32, w.dptr(), w.dlen() as u32, y.dptr(), y_stride as u32, group, eps);
        let mut p = [param(&mut px), param(&mut xs), param(&mut pw), param(&mut wp), param(&mut py), param(&mut ys), param(&mut g), param(&mut e)];
        let f = if xb {
            &self.rms_groups_2048_b[usize::from(self.stream_f16)]
        } else if self.fast_small && group == 2048 {
            &self.rms_groups_2048
        } else {
            &self.rms_groups
        };
        Self::go(f, s, Self::cfg((groups, ntok, 1), 256, 0), &mut p)
    }

    /// Gated-residual mix: `n` normalised streams `[t][streams * hidden]`, `dz` the down / inject
    /// GEMV (`[t][lowrank | streams]` rows `dz_stride` apart), `up` BF16 `[streams * hidden][lowrank]`.
    /// Writes the sub-layer input `[t][hidden]` and, unless `inj` is `None` (the final mixer), the
    /// inject scales `[t][streams]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix(
        &self,
        s: &Stream,
        n: &impl Dev<f32>,
        dz: &impl Dev<f32>,
        dz_stride: usize,
        up: &impl Dev<u16>,
        lowrank: u32,
        input: &mut impl DevMut<f32>,
        inj: Option<&mut dyn DevMut<f32>>,
        streams: u32,
        hidden: u32,
        ntok: u32,
    ) -> Result<()> {
        let (c, nt) = ((streams * hidden) as usize, ntok as usize);
        let dzw = (lowrank + if inj.is_some() { streams } else { 0 }) as usize;
        if ntok == 0 || lowrank == 0 || lowrank > 8192 || streams == 0 || streams > 32 || !hidden.is_multiple_of(8) || dz_stride < dzw {
            return Err(invalid(format!("qwen4 hc_mix: lowrank {lowrank} streams {streams} hidden {hidden} dz_stride {dz_stride}")));
        }
        need("hc n", n.dlen(), nt * c)?;
        need("hc dz", dz.dlen(), (nt - 1) * dz_stride + dzw)?;
        need("hc up", up.dlen(), c * lowrank as usize)?;
        need("hc input", input.dlen(), nt * hidden as usize)?;
        let pinj = match inj {
            Some(b) => {
                need("hc inject", b.dlen(), nt * streams as usize)?;
                b.dptr()
            }
            None => 0,
        };
        let (mut pn, mut pd, mut ds, mut pu, mut r, mut pi, mut pj, mut st, mut h) = (n.dptr(), dz.dptr(), dz_stride as u32, up.dptr(), lowrank, input.dptr(), pinj, streams, hidden);
        let mut t = ntok;
        let mut p = [param(&mut pn), param(&mut pd), param(&mut ds), param(&mut pu), param(&mut r), param(&mut pi), param(&mut pj), param(&mut st), param(&mut h), param(&mut t)];
        if streams == 4 && lowrank == 256 && ntok > self.hc_mix_tc_min && ntok <= 8 && hidden.is_multiple_of(16) {
            // L4 (B class): the dot products on tensor cores (f16 SiLU table, f32 sums).
            return Self::go(&self.hc_mix_s4r256_tc, s, Self::cfg((hidden / 16, 1, 1), 256, 0), &mut p);
        }
        if self.hc_tile && ntok > HC_TILE_MIN_T && lowrank <= HC_TILE_MAX_R && hidden.is_multiple_of(16) {
            let cfg = Self::cfg((hidden / 16, ntok.div_ceil(HC_TT), 1), 256, 4 * HC_TT * lowrank);
            return Self::go(&self.hc_mix_tiled, s, cfg, &mut p);
        }
        if self.fast_small && self.hc_mix_mt && streams == 4 && lowrank == 256 && ntok > 1 {
            // L1: up to 8 tokens a block, each warp's up values loaded once (the same bits as the per-token launch).
            return Self::go(&self.hc_mix_s4r256_mt, s, Self::cfg((hidden / 8, ntok.div_ceil(8), 1), 256, 4 * lowrank * 8), &mut p);
        }
        let f = if self.fast_small && streams == 4 && lowrank == 256 { &self.hc_mix_s4r256 } else { &self.hc_mix };
        Self::go(f, s, Self::cfg((hidden / 8, ntok, 1), 256, 4 * lowrank), &mut p[..9])
    }

    /// Q4-21: `a[t][r] = silu(dz[t][r] / S)` for `r < lowrank` and, with `inj`, `inj[t][k] = 2 sigm(dz[t][lowrank + k] / S)`
    /// (the first part of [`Qwen4Ops::hc_mix`]).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_prep(&self, s: &Stream, dz: &impl Dev<f32>, dz_stride: usize, a: &mut impl DevMut<f32>, inj: Option<&mut dyn DevMut<f32>>, lowrank: u32, streams: u32, ntok: u32) -> Result<()> {
        let nt = ntok as usize;
        let dzw = (lowrank + if inj.is_some() { streams } else { 0 }) as usize;
        if ntok == 0 || lowrank == 0 || streams == 0 || streams > 256 || dz_stride < dzw {
            return Err(invalid(format!("qwen4 hc_prep: lowrank {lowrank} streams {streams} dz_stride {dz_stride}")));
        }
        need("hc_prep dz", dz.dlen(), (nt - 1) * dz_stride + dzw)?;
        need("hc_prep a", a.dlen(), nt * lowrank as usize)?;
        let pinj = match inj {
            Some(b) => {
                need("hc_prep inject", b.dlen(), nt * streams as usize)?;
                b.dptr()
            }
            None => 0,
        };
        let (mut pd, mut ds, mut pa, mut pj, mut r, mut st) = (dz.dptr(), dz_stride as u32, a.dptr(), pinj, lowrank, streams);
        let mut p = [param(&mut pd), param(&mut ds), param(&mut pa), param(&mut pj), param(&mut r), param(&mut st)];
        Self::go(&self.hc_prep, s, Self::cfg((ntok, 1, 1), 256, 0), &mut p)
    }

    /// Q4-21: `in[t][i] = sum over k of sigm(d[t][k H + i]) n[t][k][i] / S` (the last part of [`Qwen4Ops::hc_mix`], `d` the
    /// dot products).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_comb(&self, s: &Stream, n: &impl Dev<f32>, d: &impl Dev<f32>, input: &mut impl DevMut<f32>, streams: u32, hidden: u32, ntok: u32) -> Result<()> {
        let (c, nt) = ((streams * hidden) as usize, ntok as usize);
        if ntok == 0 || streams == 0 || hidden == 0 {
            return Err(invalid(format!("qwen4 hc_comb: streams {streams} hidden {hidden}")));
        }
        need("hc_comb n", n.dlen(), nt * c)?;
        need("hc_comb d", d.dlen(), nt * c)?;
        need("hc_comb input", input.dlen(), nt * hidden as usize)?;
        let (mut pn, mut pd, mut pi, mut st, mut h) = (n.dptr(), d.dptr(), input.dptr(), streams, hidden);
        let mut p = [param(&mut pn), param(&mut pd), param(&mut pi), param(&mut st), param(&mut h)];
        Self::go(&self.hc_comb, s, Self::cfg((hidden.div_ceil(256), ntok, 1), 256, 0), &mut p)
    }

    /// Q4-21: `out[i] = input[i] / d` for `i < n`.
    pub fn div_u32(&self, s: &Stream, input: &impl Dev<u32>, out: &mut impl DevMut<u32>, d: u32, n: u32) -> Result<()> {
        if n == 0 || d == 0 {
            return Err(invalid(format!("qwen4 div_u32: n {n} d {d}")));
        }
        need("div_u32 in", input.dlen(), n as usize)?;
        need("div_u32 out", out.dlen(), n as usize)?;
        let (mut pi, mut po, mut dd, mut nn) = (input.dptr(), out.dptr(), d, n);
        let mut p = [param(&mut pi), param(&mut po), param(&mut dd), param(&mut nn)];
        Self::go(&self.div_u32, s, Self::cfg((n.div_ceil(256), 1, 1), 256, 0), &mut p)
    }

    /// Q4-21 (`ASTRAL_Q4_HC_IRMS=1`): [`Qwen4Ops::hc_inject`] followed by [`Qwen4Ops::rms_groups`] of the updated rows into
    /// `n` (group `hidden`, `streams` groups, both strides `streams * hidden`) in one pass, the same bits as the two launches.
    /// Only the 2048-wide RMS kernel of `fast_small` has a fused form: returns false, launching nothing, otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_inject_rms(
        &self,
        s: &Stream,
        x: &mut impl DevMut<f32>,
        y: &impl Dev<f32>,
        inj: &impl Dev<f32>,
        w: &impl Dev<f32>,
        n: &mut impl DevMut<f32>,
        streams: u32,
        hidden: u32,
        eps: f32,
        ntok: u32,
    ) -> Result<bool> {
        if !self.fast_small || hidden != 2048 || streams == 0 {
            return Ok(false);
        }
        let (nt, width) = (ntok as usize, (streams * hidden) as usize);
        if ntok == 0 || w.dlen() == 0 || !width.is_multiple_of(w.dlen()) {
            return Err(invalid(format!("qwen4 hc_inject_rms: {streams} x {hidden}, weight {}", w.dlen())));
        }
        need("inject x", x.dlen(), nt * width)?;
        need("inject y", y.dlen(), nt * hidden as usize)?;
        need("inject scales", inj.dlen(), nt * streams as usize)?;
        need("rms y", n.dlen(), nt * width)?;
        let (mut px, mut py, mut pj, mut pw, mut wp, mut pn, mut st, mut e) = (x.dptr(), y.dptr(), inj.dptr(), w.dptr(), w.dlen() as u32, n.dptr(), streams, eps);
        let mut p = [param(&mut px), param(&mut py), param(&mut pj), param(&mut pw), param(&mut wp), param(&mut pn), param(&mut st), param(&mut e)];
        Self::go(&self.hc_inject_rms_2048, s, Self::cfg((streams, ntok, 1), 256, 0), &mut p)?;
        Ok(true)
    }

    /// Q4-21 (`ASTRAL_Q4_HC_LAZY=1`): [`Qwen4Ops::hc_inject_rms`] storing each updated row's `1 / rms` in `inv[t][k]` instead of the
    /// normalised streams (the consumers normalise as they read: [`crate::ops::Gemv::launch_bf16_norm`],
    /// [`crate::ops::Gemv::hc_mix_mma_norm`]). Returns false, launching nothing, where `hc_inject_rms` would.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_inject_inv<T: DeviceCopy>(
        &self,
        s: &Stream,
        x: &mut impl DevMut<T>,
        y: &impl Dev<f32>,
        inj: &impl Dev<f32>,
        inv: &mut impl DevMut<f32>,
        streams: u32,
        hidden: u32,
        eps: f32,
        ntok: u32,
    ) -> Result<bool> {
        if !self.fast_small || hidden != 2048 || streams == 0 {
            return Ok(false);
        }
        let nt = ntok as usize;
        if ntok == 0 {
            return Err(invalid("qwen4 hc_inject_inv: no tokens".into()));
        }
        need("inject x", x.dlen(), nt * (streams * hidden) as usize)?;
        need("inject y", y.dlen(), nt * hidden as usize)?;
        need("inject scales", inj.dlen(), nt * streams as usize)?;
        need("inject inv", inv.dlen(), nt * streams as usize)?;
        let xb = bf16_streams::<T>("hc_inject_inv")?;
        let (mut px, mut py, mut pj, mut pi, mut st, mut e) = (x.dptr(), y.dptr(), inj.dptr(), inv.dptr(), streams, eps);
        let mut p = [param(&mut px), param(&mut py), param(&mut pj), param(&mut pi), param(&mut st), param(&mut e)];
        Self::go(if xb { &self.hc_inject_inv_2048_b[usize::from(self.stream_f16)] } else { &self.hc_inject_inv_2048 }, s, Self::cfg((streams, ntok, 1), 256, 0), &mut p)?;
        Ok(true)
    }

    /// Q4-21 (`ASTRAL_Q4_COMB_INJ`): [`Qwen4Ops::moe_combine`] into a row that is never stored, then [`Qwen4Ops::hc_inject_inv`] of it,
    /// in one kernel (one block per token): the same bits. Returns false, launching nothing, where `hc_inject_inv` would.
    /// L4: `y` f16 when it holds u16 (`ASTRAL_Q4_PF_Y16`, with f16 streams only).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_inject_inv<T: DeviceCopy, Y: DeviceCopy>(
        &self,
        s: &Stream,
        x: &mut impl DevMut<T>,
        y: &impl Dev<Y>,
        w: &impl Dev<f32>,
        k: u32,
        sy: &impl Dev<f32>,
        sg: &impl Dev<f32>,
        sg_stride: usize,
        inj: &impl Dev<f32>,
        inv: &mut impl DevMut<f32>,
        streams: u32,
        hidden: u32,
        eps: f32,
        ntok: u32,
    ) -> Result<bool> {
        if !self.fast_small || hidden != 2048 || streams == 0 {
            return Ok(false);
        }
        let nt = ntok as usize;
        if ntok == 0 || sg_stride == 0 {
            return Err(invalid("qwen4 moe_combine_inject_inv: need tokens and a shared-gate stride".into()));
        }
        need("combine y", y.dlen(), nt * (k * hidden) as usize)?;
        need("combine w", w.dlen(), nt * k as usize)?;
        need("combine shared", sy.dlen(), nt * hidden as usize)?;
        need("combine shared gate", sg.dlen(), (nt - 1) * sg_stride + 1)?;
        need("inject x", x.dlen(), nt * (streams * hidden) as usize)?;
        need("inject scales", inj.dlen(), nt * streams as usize)?;
        need("inject inv", inv.dlen(), nt * streams as usize)?;
        let (mut px, mut py, mut pw, mut kk, mut ps, mut pg, mut gs) = (x.dptr(), y.dptr(), w.dptr(), k, sy.dptr(), sg.dptr(), sg_stride as u32);
        let (mut pj, mut pi, mut st, mut e) = (inj.dptr(), inv.dptr(), streams, eps);
        let mut p = [param(&mut px), param(&mut py), param(&mut pw), param(&mut kk), param(&mut ps), param(&mut pg), param(&mut gs), param(&mut pj), param(&mut pi), param(&mut st), param(&mut e)];
        let f = match (bf16_streams::<T>("moe_combine_inject_inv")?, bf16_streams::<Y>("moe_combine_inject_inv y")?) {
            (true, true) if self.stream_f16 => &self.moe_combine_inject_inv_2048_hy,
            (_, true) => return Err(invalid("qwen4 moe_combine_inject_inv: f16 y needs f16 streams".into())),
            (true, false) => &self.moe_combine_inject_inv_2048_b[usize::from(self.stream_f16)],
            (false, false) => &self.moe_combine_inject_inv_2048,
        };
        Self::go(f, s, Self::cfg((ntok, 1, 1), 256, 0), &mut p)?;
        Ok(true)
    }

    /// L1 (v3.0.421): with `on` (and fast_small) [`Qwen4Ops::hc_mix`] of 2 or more tokens at 4 streams, rank 256 runs
    /// `astral_q4_hc_mix_s4r256_mt` (`ASTRAL_Q4_HC_MIX_MT=1`): the same bits.
    pub fn set_hc_mix_mt(&mut self, on: bool) {
        self.hc_mix_mt = on;
    }

    /// L4 (v3.0.444, `ASTRAL_Q4_HC_MIX_TC`): [`Qwen4Ops::hc_mix`] of more than `m` and at most 8 tokens through
    /// `astral_q4_hc_mix_s4r256_tc` (4 streams, rank 256; 8: never).
    pub fn set_hc_mix_tc_min(&mut self, m: u32) {
        self.hc_mix_tc_min = m;
    }

    /// L1 (v3.0.422): whether the draft runs its attention as [`Qwen4Ops::draft_attn_split`] (`ASTRAL_Q4_DRAFT_ATTN2=1`).
    pub fn draft_attn2(&self) -> bool {
        self.draft_attn2
    }

    /// Q4-21: whether the 2048-wide RMS kernels (and their fused forms) are on (`ASTRAL_Q4_FAST_SMALL`).
    pub fn set_fast_small(&mut self, on: bool) {
        self.fast_small = on;
    }

    /// The [`Qwen4Ops::set_fast_small`] setting (L4: the 16-bit-stream kernels exist only in its 2048-wide forms).
    pub fn fast_small(&self) -> bool {
        self.fast_small
    }

    /// L4: whether u16 residual streams hold f16 (`ASTRAL_Q4_PF_F16S=1`) rather than BF16 values.
    pub fn set_stream_f16(&mut self, on: bool) {
        self.stream_f16 = on;
    }

    /// The [`Qwen4Ops::set_stream_f16`] setting.
    pub fn stream_f16(&self) -> bool {
        self.stream_f16
    }

    /// `x[t][k][i] += y[t][i] * inj[t][k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_inject<T: DeviceCopy>(&self, s: &Stream, x: &mut impl DevMut<T>, y: &impl Dev<f32>, inj: &impl Dev<f32>, streams: u32, hidden: u32, ntok: u32) -> Result<()> {
        let xb = bf16_streams::<T>("hc_inject")?;
        let nt = ntok as usize;
        need("inject x", x.dlen(), nt * (streams * hidden) as usize)?;
        need("inject y", y.dlen(), nt * hidden as usize)?;
        need("inject scales", inj.dlen(), nt * streams as usize)?;
        let (mut px, mut py, mut pj, mut st, mut h) = (x.dptr(), y.dptr(), inj.dptr(), streams, hidden);
        let mut p = [param(&mut px), param(&mut py), param(&mut pj), param(&mut st), param(&mut h)];
        Self::go(if xb { &self.hc_inject_b[usize::from(self.stream_f16)] } else { &self.hc_inject }, s, Self::cfg(((streams * hidden).div_ceil(256), ntok, 1), 256, 0), &mut p)
    }

    /// FP8 E4M3 bytes to f32 times `scale` (`n` values).
    pub fn fp8_rows(&self, s: &Stream, rows: &impl Dev<u8>, out: &mut impl DevMut<f32>, scale: f32, n: usize) -> Result<()> {
        need("fp8 rows", rows.dlen(), n)?;
        need("fp8 out", out.dlen(), n)?;
        let (mut pr, mut po, mut sc, mut nn) = (rows.dptr(), out.dptr(), scale, n as u64);
        let mut p = [param(&mut pr), param(&mut po), param(&mut sc), param(&mut nn)];
        Self::go(&self.fp8_rows, s, Self::cfg((grid1(n as u64), 1, 1), 256, 0), &mut p)
    }

    /// PLE gate per token and stream: `gated` (the PLE output before its conv term) and `line`
    /// (the conv input), both `[t][streams * hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate<T: DeviceCopy>(
        &self,
        s: &Stream,
        key: &impl Dev<f32>,
        x: &impl Dev<T>,
        value: &impl Dev<f32>,
        nk: &impl Dev<f32>,
        nq: &impl Dev<f32>,
        nc: &impl Dev<f32>,
        gated: &mut impl DevMut<f32>,
        line: &mut impl DevMut<f32>,
        streams: u32,
        hidden: u32,
        eps: f32,
        ntok: u32,
    ) -> Result<()> {
        let (c, nt) = ((streams * hidden) as usize, ntok as usize);
        for (what, len, want) in [
            ("key", key.dlen(), nt * c),
            ("x", x.dlen(), nt * c),
            ("value", value.dlen(), nt * hidden as usize),
            ("norm_key", nk.dlen(), c),
            ("norm_query", nq.dlen(), c),
            ("norm_conv", nc.dlen(), c),
            ("gated", gated.dlen(), nt * c),
            ("line", line.dlen(), nt * c),
        ] {
            need(&format!("ple {what}"), len, want)?;
        }
        let (mut pk, mut px, mut pv, mut pnk, mut pnq, mut pnc, mut pg, mut pl, mut st, mut h, mut e) =
            (key.dptr(), x.dptr(), value.dptr(), nk.dptr(), nq.dptr(), nc.dptr(), gated.dptr(), line.dptr(), streams, hidden, eps);
        let mut p = [param(&mut pk), param(&mut px), param(&mut pv), param(&mut pnk), param(&mut pnq), param(&mut pnc), param(&mut pg), param(&mut pl), param(&mut st), param(&mut h), param(&mut e)];
        let f = if bf16_streams::<T>("ple_gate")? { &self.ple_gate_b[usize::from(self.stream_f16)] } else { &self.ple_gate };
        Self::go(f, s, Self::cfg((streams, ntok, 1), 256, 0), &mut p)
    }

    /// PLE dilated conv + SiLU added to `out`, then the state update (`state`: `[hist][channels]`,
    /// `hist = (kernel - 1) * dilation`; `w`: `[channels][kernel]`).
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv(
        &self,
        s: &Stream,
        out: &mut impl DevMut<f32>,
        line: &impl Dev<f32>,
        state: &mut impl DevMut<f32>,
        w: &impl Dev<f32>,
        channels: u32,
        kernel: u32,
        dilation: u32,
        ntok: u32,
    ) -> Result<()> {
        let (c, nt) = (channels as usize, ntok as usize);
        if kernel == 0 || dilation == 0 || ntok == 0 {
            return Err(invalid(format!("qwen4 ple_conv: kernel {kernel} dilation {dilation} tokens {ntok}")));
        }
        let hist = (kernel - 1) * dilation;
        need("ple conv out", out.dlen(), nt * c)?;
        need("ple conv line", line.dlen(), nt * c)?;
        need("ple conv state", state.dlen(), hist as usize * c)?;
        need("ple conv weight", w.dlen(), c * kernel as usize)?;
        let (mut po, mut pl, mut ps, mut pw, mut ch, mut k, mut d, mut hi) = (out.dptr(), line.dptr(), state.dptr(), w.dptr(), channels, kernel, dilation, hist);
        let mut p = [param(&mut po), param(&mut pl), param(&mut ps), param(&mut pw), param(&mut ch), param(&mut k), param(&mut d), param(&mut hi)];
        Self::go(&self.ple_conv, s, Self::cfg((channels.div_ceil(256), ntok, 1), 256, 0), &mut p)?;
        self.ple_conv_state(s, line, state, channels, kernel, dilation, ntok)
    }

    /// The state update of [`Qwen4Ops::ple_conv`] alone (LQ-PW05's state-only commit): `state` becomes the last
    /// `hist` rows of `[state; line[0..ntok)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv_state(&self, s: &Stream, line: &impl Dev<f32>, state: &mut impl DevMut<f32>, channels: u32, kernel: u32, dilation: u32, ntok: u32) -> Result<()> {
        if kernel == 0 || dilation == 0 || ntok == 0 {
            return Err(invalid(format!("qwen4 ple_conv_state: kernel {kernel} dilation {dilation} tokens {ntok}")));
        }
        let hist = (kernel - 1) * dilation;
        need("ple conv line", line.dlen(), ntok as usize * channels as usize)?;
        need("ple conv state", state.dlen(), hist as usize * channels as usize)?;
        let (mut pl, mut ps, mut ch, mut hi, mut n) = (line.dptr(), state.dptr(), channels, hist, ntok);
        let mut p = [param(&mut pl), param(&mut ps), param(&mut ch), param(&mut hi), param(&mut n)];
        Self::go(&self.ple_conv_state, s, Self::cfg((channels.div_ceil(256), 1, 1), 256, 0), &mut p)
    }

    /// GDN output norm: `y = rms(x_h) * w * gate(z_h)` per value head (f32 out).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_norm(
        &self,
        s: &Stream,
        x: &impl Dev<f32>,
        z: &impl Dev<f32>,
        z_stride: usize,
        w: &impl Dev<f32>,
        y: &mut impl DevMut<f32>,
        vh: u32,
        dv: u32,
        eps: f32,
        gate: NormGate,
        ntok: u32,
    ) -> Result<()> {
        let n = (ntok * vh * dv) as usize;
        if ntok == 0 || dv == 0 || dv > 1024 || !dv.is_multiple_of(32) || z_stride < (vh * dv) as usize {
            return Err(invalid(format!("qwen4 gated_norm: dv {dv} z_stride {z_stride}")));
        }
        need("gated_norm x", x.dlen(), n)?;
        need("gated_norm z", z.dlen(), (ntok as usize - 1) * z_stride + (vh * dv) as usize)?;
        need("gated_norm w", w.dlen(), dv as usize)?;
        need("gated_norm y", y.dlen(), n)?;
        let (mut px, mut pz, mut zs, mut pw, mut py, mut v, mut d, mut e, mut kind) = (x.dptr(), z.dptr(), z_stride as u32, w.dptr(), y.dptr(), vh, dv, eps, gate as u32);
        let mut p = [param(&mut px), param(&mut pz), param(&mut zs), param(&mut pw), param(&mut py), param(&mut v), param(&mut d), param(&mut e), param(&mut kind)];
        Self::go(&self.gated_norm, s, Self::cfg((vh, ntok, 1), dv, 0), &mut p)
    }

    /// Q4-21 (`ASTRAL_Q4_PREQ=1`): [`Qwen4Ops::gated_norm`] quantised per 32 values into `out` (`ntok` vectors of `vh dv`), as
    /// [`crate::ops::Gemv::quantize`] would quantise its output: the same int8 values and scales. dv % 32 == 0.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_norm_q8(
        &self,
        s: &Stream,
        x: &impl Dev<f32>,
        z: &impl Dev<f32>,
        z_stride: usize,
        w: &impl Dev<f32>,
        out: &mut QAct,
        vh: u32,
        dv: u32,
        eps: f32,
        gate: NormGate,
        ntok: u32,
    ) -> Result<()> {
        let n = (ntok * vh * dv) as usize;
        if ntok == 0 || dv == 0 || dv > 1024 || !dv.is_multiple_of(32) || z_stride < (vh * dv) as usize || out.k != vh * dv {
            return Err(invalid(format!("qwen4 gated_norm_q8: dv {dv} z_stride {z_stride}, activations k {}", out.k)));
        }
        need("gated_norm x", x.dlen(), n)?;
        need("gated_norm z", z.dlen(), (ntok as usize - 1) * z_stride + (vh * dv) as usize)?;
        need("gated_norm w", w.dlen(), dv as usize)?;
        let (pq, pd, _) = out.planes_for(ntok)?;
        let (mut px, mut pz, mut zs, mut pw, mut q, mut d_, mut v, mut d, mut e, mut kind) = (x.dptr(), z.dptr(), z_stride as u32, w.dptr(), pq, pd, vh, dv, eps, gate as u32);
        let mut p = [param(&mut px), param(&mut pz), param(&mut zs), param(&mut pw), param(&mut q), param(&mut d_), param(&mut v), param(&mut d), param(&mut e), param(&mut kind)];
        Self::go(&self.gated_norm_q8, s, Self::cfg((vh, ntok, 1), dv, 0), &mut p)
    }

    /// Q4-21 (`ASTRAL_Q4_PREQ=1`): `x sigmoid(g)` (`ntok` rows of `k`, contiguous) quantised per 32 values into `out`, as
    /// [`Qwen4Ops::mul_sigmoid`] then [`crate::ops::Gemv::quantize`] would: the same int8 values and scales; x is not updated.
    pub fn mul_sigmoid_q8(&self, s: &Stream, x: &impl Dev<f32>, g: &impl Dev<f32>, out: &mut QAct, k: u32, ntok: u32) -> Result<()> {
        let n = ntok as usize * k as usize;
        if ntok == 0 || !k.is_multiple_of(32) || out.k != k {
            return Err(invalid(format!("qwen4 mul_sigmoid_q8: k {k}, activations k {}", out.k)));
        }
        need("mul_sigmoid x", x.dlen(), n)?;
        need("mul_sigmoid g", g.dlen(), n)?;
        let (pq, pd, _) = out.planes_for(ntok)?;
        let groups = (n / 32) as u32;
        let (mut px, mut pg, mut q, mut d, mut gr) = (x.dptr(), g.dptr(), pq, pd, groups);
        let mut p = [param(&mut px), param(&mut pg), param(&mut q), param(&mut d), param(&mut gr)];
        Self::go(&self.mul_sigmoid_q8, s, Self::cfg((groups.div_ceil(8), 1, 1), 256, 0), &mut p)
    }

    /// Indexer queries (normalised, rotated at their positions) into `qi` (`[t][ih][idim]`), the
    /// raw indexer keys into the ring `raw` (`[ring][idim]`, `ring = raw.dlen() / idim`, row =
    /// position % ring: at least `ntok + c - 1` rows, or the whole capacity), then the keys of the
    /// blocks this launch completes into `bkeys` (`[capacity / c][idim]`). `qk` rows: `ih` query
    /// heads then the key head, starting at column `off`.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_prep(
        &self,
        s: &Stream,
        qk: &impl Dev<f32>,
        row_stride: usize,
        off: usize,
        qn: &impl Dev<f32>,
        kn: &impl Dev<f32>,
        qi: &mut impl DevMut<f32>,
        raw: &mut impl DevMut<f32>,
        bkeys: &mut impl DevMut<f32>,
        pos: &impl Dev<i32>,
        ih: u32,
        idim: u32,
        c: u32,
        rot: u32,
        theta: f32,
        eps: f32,
        capacity: u32,
        ntok: u32,
    ) -> Result<()> {
        let nt = ntok as usize;
        let w = ((ih + 1) * idim) as usize;
        if ntok == 0 || ih == 0 || c == 0 || idim > 256 || !idim.is_multiple_of(32) || rot > idim || !rot.is_multiple_of(2) || capacity == 0 || row_stride < off + w {
            return Err(invalid(format!("qwen4 idx_prep: ih {ih} idim {idim} c {c} rot {rot} stride {row_stride} off {off}")));
        }
        need("idx qk", qk.dlen(), (nt - 1) * row_stride + off + w)?;
        need("idx q norm", qn.dlen(), idim as usize)?;
        need("idx k norm", kn.dlen(), idim as usize)?;
        need("idx qi", qi.dlen(), nt * (ih * idim) as usize)?;
        let ring = (raw.dlen() / idim as usize).min(u32::MAX as usize) as u32;
        if ring < capacity.min(ntok + c - 1) {
            return Err(invalid(format!("qwen4 idx_prep: raw key ring of {ring} rows; a launch of {ntok} needs {} (or the capacity {capacity})", ntok + c - 1)));
        }
        need("idx block keys", bkeys.dlen(), (capacity / c * idim) as usize)?;
        need("idx pos", pos.dlen(), 1)?;
        let (mut pq, mut rs, mut of, mut pqn, mut pqi, mut pr, mut pp, mut h, mut d, mut ro, mut th, mut e, mut cap) =
            (qk.dptr(), row_stride as u32, off as u32, qn.dptr(), qi.dptr(), raw.dptr(), pos.dptr(), ih, idim, rot, theta, eps, capacity);
        let mut rg = ring;
        let mut p = [
            param(&mut pq),
            param(&mut rs),
            param(&mut of),
            param(&mut pqn),
            param(&mut pqi),
            param(&mut pr),
            param(&mut pp),
            param(&mut h),
            param(&mut d),
            param(&mut ro),
            param(&mut th),
            param(&mut e),
            param(&mut cap),
            param(&mut rg),
        ];
        Self::go(&self.idx_store, s, Self::cfg((ih + 1, ntok, 1), idim, 0), &mut p)?;
        let (mut pr, mut pb, mut pkn, mut pp, mut n, mut cc, mut d, mut ro, mut th, mut e, mut rg) = (raw.dptr(), bkeys.dptr(), kn.dptr(), pos.dptr(), ntok, c, idim, rot, theta, eps, ring);
        let mut p = [param(&mut pr), param(&mut pb), param(&mut pkn), param(&mut pp), param(&mut n), param(&mut cc), param(&mut d), param(&mut ro), param(&mut th), param(&mut e), param(&mut rg)];
        // L4 (ASTRAL_Q4_IDX_K16): the f16 block keys (the same keys rounded, in the buffer's first half).
        let blocks = if self.k16(ih, idim) { &self.idx_blocks16 } else { &self.idx_blocks };
        Self::go(blocks, s, Self::cfg((ntok / c + 1, 1, 1), idim, 0), &mut p)
    }

    /// Block scores and the kept blocks of every query (`kept`: `[t][k]`, ascending; `nkept`:
    /// `[t]`). `nbmax` bounds the complete blocks of the last query (`capacity / c`). The queries are
    /// scored in groups of `scores.dlen() / nbmax` rows, so the score buffer's size is a byte cap
    /// independent of the launch size; each query's scores and kept blocks are the same as in one pass.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_select(
        &self,
        s: &Stream,
        qi: &impl Dev<f32>,
        bkeys: &impl Dev<f32>,
        scores: &mut impl DevMut<f32>,
        kept: &mut impl DevMut<i32>,
        nkept: &mut impl DevMut<i32>,
        pos: &impl Dev<i32>,
        ih: u32,
        idim: u32,
        c: u32,
        k: u32,
        nbmax: u32,
        ntok: u32,
    ) -> Result<()> {
        let nt = ntok as usize;
        if ntok == 0 || nbmax == 0 || k == 0 || idim == 0 {
            return Err(invalid(format!("qwen4 idx_select: nbmax {nbmax} k {k}")));
        }
        need("idx qi", qi.dlen(), nt * (ih * idim) as usize)?;
        need("idx block keys", bkeys.dlen(), (nbmax * idim) as usize)?;
        need("idx kept", kept.dlen(), nt * k as usize)?;
        need("idx nkept", nkept.dlen(), nt)?;
        let rows = (scores.dlen() / nbmax as usize).min(nt) as u32;
        if rows == 0 {
            return Err(invalid(format!("qwen4 idx_select: score buffer of {} values, under one row of {nbmax}", scores.dlen())));
        }
        let rows = if self.idx_g && rows > IDX_G { rows - rows % IDX_G } else { rows };
        // M4-B: query rows per block of astral_q4_idx_score_rt (0: the row-per-block kernel).
        let row_bytes = 4 * ih * idim;
        // L4 (ASTRAL_Q4_IDX_K16): f16 keys are read only by astral_q4_idx_score_rt16 and (IDX_MMA) _mma16, whatever IDX_ROWS / MMA2 /
        // MMA3 / PF say.
        let k16 = self.k16(ih, idim);
        let rt = if (self.idx_rows || k16) && idim == 128 && matches!(ih, 1 | 2 | 4) { IDX_RT.min(IDX_RT_SMEM / row_bytes) } else { 0 };
        let mut t0 = 0u32;
        while t0 < ntok {
            let g = rows.min(ntok - t0);
            let (mut pq, mut pb, mut ps, mut pp, mut h, mut d, mut cc, mut nb, mut first) = (qi.dptr(), bkeys.dptr(), scores.dptr(), pos.dptr(), ih, idim, c, nbmax, t0);
            if self.idx_mma && idim == 128 && ntok > 16 {
                let mut gr = g;
                let mut p = [param(&mut pq), param(&mut pb), param(&mut ps), param(&mut pp), param(&mut h), param(&mut d), param(&mut cc), param(&mut nb), param(&mut first), param(&mut gr)];
                if k16 {
                    Self::go(&self.idx_score_mma16, s, Self::cfg((nbmax.div_ceil(64), g.div_ceil(64), 1), 128, 0), &mut p)?;
                } else if self.idx_mma2 {
                    Self::go(&self.idx_score_mma2, s, Self::cfg((nbmax.div_ceil(128), g.div_ceil(64), 1), 256, IDXM2_SMEM), &mut p)?;
                } else {
                    let k = if self.idx_mma3 {
                        &self.idx_score_mma3
                    } else if self.idx_pf {
                        &self.idx_score_mma_pf
                    } else {
                        &self.idx_score_mma
                    };
                    Self::go(k, s, Self::cfg((nbmax.div_ceil(64), g.div_ceil(64), 1), 128, 0), &mut p)?;
                }
            } else if rt > 0 {
                let (mut gr, mut rr) = (g, rt);
                let mut p =
                    [param(&mut pq), param(&mut pb), param(&mut ps), param(&mut pp), param(&mut h), param(&mut d), param(&mut cc), param(&mut nb), param(&mut first), param(&mut gr), param(&mut rr)];
                let f = if k16 { &self.idx_score_rt16 } else { &self.idx_score_rt };
                Self::go(f, s, Self::cfg((nbmax.div_ceil(64), g.div_ceil(rt), 1), 256, rt * row_bytes), &mut p)?;
            } else {
                let mut p = [param(&mut pq), param(&mut pb), param(&mut ps), param(&mut pp), param(&mut h), param(&mut d), param(&mut cc), param(&mut nb), param(&mut first)];
                Self::go(&self.idx_score, s, Self::cfg((nbmax.div_ceil(8), g, 1), 256, 0), &mut p)?;
            }
            let (mut ps, mut nb, mut pk, mut pn, mut pp, mut cc, mut kk, mut first) = (scores.dptr(), nbmax, kept.dptr(), nkept.dptr(), pos.dptr(), c, k, t0);
            let mut p = [param(&mut ps), param(&mut nb), param(&mut pk), param(&mut pn), param(&mut pp), param(&mut cc), param(&mut kk), param(&mut first)];
            // Segments of TOPK_SEG_S scores; the per-segment kept indexes and counts go to kept's rows past ntok.
            let segs = nbmax.div_ceil(TOPK_SEG_S);
            let ws_rows = (g * segs * k + g * segs).div_ceil(k);
            if self.topk3 && self.topk_seg && g <= TOPK_SEG_ROWS && (2..=32).contains(&segs) && segs * k <= TOPK_SEG_CAP && kept.dlen() >= ((ntok + ws_rows) * k) as usize {
                let wi = kept.dptr() + u64::from(ntok * k) * 4;
                let wn = wi + u64::from(g * segs * k) * 4;
                let (mut pwi, mut pwn, mut ss, mut np) = (wi, wn, TOPK_SEG_S, segs);
                let mut p1 = [param(&mut ps), param(&mut nb), param(&mut pwi), param(&mut pwn), param(&mut pp), param(&mut cc), param(&mut kk), param(&mut first), param(&mut ss), param(&mut np)];
                Self::go(&self.idx_topk_seg, s, Self::cfg((segs, g, 1), 1024, 0), &mut p1)?;
                let mut p2 = [
                    param(&mut ps),
                    param(&mut nb),
                    param(&mut pwi),
                    param(&mut pwn),
                    param(&mut pk),
                    param(&mut pn),
                    param(&mut pp),
                    param(&mut cc),
                    param(&mut kk),
                    param(&mut first),
                    param(&mut ss),
                    param(&mut np),
                ];
                Self::go(&self.idx_topk_merge, s, Self::cfg((g, 1, 1), 1024, segs * k * 8), &mut p2)?;
                t0 += g;
                continue;
            }
            let (sel, smem) = if self.topk3 && self.topk5 {
                (&self.idx_topk5, TOPK4_SMEM)
            } else if self.topk3 && self.topk4 {
                (&self.idx_topk4, TOPK4_SMEM)
            } else if self.topk3 {
                (&self.idx_topk3, 0)
            } else if self.topk2 {
                (&self.idx_topk2, 0)
            } else {
                (&self.idx_topk, 0)
            };
            Self::go(sel, s, Self::cfg((g, 1, 1), 1024, smem), &mut p)?;
            t0 += g;
        }
        Ok(())
    }

    /// Attention of `ntok` queries (`q`: `[t][heads][256]`, normalised and rotated) over their kept
    /// positions in the f16 cache, into `out` (`[t][heads][256]`); `work`: [`sparse_workspace`].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse(
        &self,
        s: &Stream,
        q: &impl Dev<f32>,
        kc: &impl Dev<u16>,
        vc: &impl Dev<u16>,
        work: &mut impl DevMut<f32>,
        out: &mut impl DevMut<f32>,
        kept: &impl Dev<i32>,
        nkept: &impl Dev<i32>,
        k: u32,
        pos: &impl Dev<i32>,
        heads: u32,
        kvh: u32,
        c: u32,
        capacity: u32,
        ntok: u32,
    ) -> Result<()> {
        let nt = ntok as usize;
        if ntok == 0 || kvh == 0 || !heads.is_multiple_of(kvh) || c == 0 || capacity == 0 {
            return Err(invalid(format!("qwen4 attn_sparse: heads {heads} kv {kvh} c {c}")));
        }
        let max_splits = sparse_max_splits(k);
        need("sparse q", q.dlen(), nt * (heads * Q4_HD) as usize)?;
        need("sparse k cache", kc.dlen(), (capacity * kvh * Q4_HD) as usize)?;
        need("sparse v cache", vc.dlen(), (capacity * kvh * Q4_HD) as usize)?;
        need("sparse workspace", work.dlen(), sparse_workspace(ntok, heads, max_splits))?;
        need("sparse out", out.dlen(), nt * (heads * Q4_HD) as usize)?;
        need("sparse kept", kept.dlen(), nt * k as usize)?;
        need("sparse nkept", nkept.dlen(), nt)?;
        let scale = 1.0 / (Q4_HD as f32).sqrt();
        let (mut pq, mut pk, mut pv, mut pw, mut pke, mut pn, mut kk, mut pp, mut h, mut kv, mut sc, mut cc, mut cap, mut ms) =
            (q.dptr(), kc.dptr(), vc.dptr(), work.dptr(), kept.dptr(), nkept.dptr(), k, pos.dptr(), heads, kvh, scale, c, capacity, max_splits);
        let mut p = [
            param(&mut pq),
            param(&mut pk),
            param(&mut pv),
            param(&mut pw),
            param(&mut pke),
            param(&mut pn),
            param(&mut kk),
            param(&mut pp),
            param(&mut h),
            param(&mut kv),
            param(&mut sc),
            param(&mut cc),
            param(&mut cap),
            param(&mut ms),
        ];
        Self::go(&self.attn_sparse, s, Self::cfg((heads, max_splits, ntok), 128, 0), &mut p)?;
        let (mut pw, mut po, mut pn, mut pp, mut cc, mut cap, mut ms) = (work.dptr(), out.dptr(), nkept.dptr(), pos.dptr(), c, capacity, max_splits);
        let mut p = [param(&mut pw), param(&mut po), param(&mut pn), param(&mut pp), param(&mut cc), param(&mut cap), param(&mut ms)];
        Self::go(&self.attn_sparse_merge, s, Self::cfg((heads, ntok, 1), 256, 0), &mut p)
    }

    /// Q4-17b: `QwenOps::attn_prep` with the K and V rows stored in FP8 E4M3 (qwen4.cu `astral_q4_attn_prep8`): `kc`,
    /// `vc` hold `[capacity][kvh][256]` bytes and `ks`, `vs` `[capacity][kvh]` scales (amax / 448 of the row's head);
    /// `q_out` and `gate_out` as there, bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep8(
        &self,
        s: &Stream,
        qkv: &impl Dev<f32>,
        row_stride: usize,
        qn: &impl Dev<f32>,
        kn: &impl Dev<f32>,
        q_out: &mut impl DevMut<f32>,
        gate_out: &mut impl DevMut<f32>,
        kc: &mut impl DevMut<u8>,
        vc: &mut impl DevMut<u8>,
        ks: &mut impl DevMut<f32>,
        vs: &mut impl DevMut<f32>,
        pos: &impl Dev<i32>,
        heads: u32,
        kvh: u32,
        rot: u32,
        theta: f32,
        eps: f32,
        capacity: u32,
        ntok: u32,
    ) -> Result<()> {
        let hd = Q4_HD;
        let width = ((2 * heads + 2 * kvh) * hd) as usize;
        if kvh == 0 || !heads.is_multiple_of(kvh) || rot > hd || !rot.is_multiple_of(2) || capacity == 0 || ntok == 0 || row_stride < width {
            return Err(invalid(format!("qwen4 attn_prep8: heads {heads} kv {kvh} rot {rot} stride {row_stride}")));
        }
        let nt = ntok as usize;
        need("attn8 qkv", qkv.dlen(), (nt - 1) * row_stride + width)?;
        need("attn8 q norm", qn.dlen(), hd as usize)?;
        need("attn8 k norm", kn.dlen(), hd as usize)?;
        need("attn8 q out", q_out.dlen(), nt * (heads * hd) as usize)?;
        need("attn8 gate out", gate_out.dlen(), nt * (heads * hd) as usize)?;
        need("attn8 k cache", kc.dlen(), (capacity * kvh * hd) as usize)?;
        need("attn8 v cache", vc.dlen(), (capacity * kvh * hd) as usize)?;
        need("attn8 k scales", ks.dlen(), (capacity * kvh) as usize)?;
        need("attn8 v scales", vs.dlen(), (capacity * kvh) as usize)?;
        need("attn8 pos", pos.dlen(), 1)?;
        let kp = qkv.dptr() + (2 * heads * hd) as u64 * 4;
        let vp = kp + (kvh * hd) as u64 * 4;
        let (mut a, mut b, mut c, mut rs, mut d, mut e, mut f, mut g) = (qkv.dptr(), kp, vp, row_stride as u32, qn.dptr(), kn.dptr(), q_out.dptr(), gate_out.dptr());
        let (mut pk, mut pv, mut pks, mut pvs, mut pp) = (kc.dptr(), vc.dptr(), ks.dptr(), vs.dptr(), pos.dptr());
        let (mut hh, mut kk, mut dd, mut rr, mut th, mut ep, mut cap) = (heads, kvh, hd, rot, theta, eps, capacity);
        let mut p = [
            param(&mut a),
            param(&mut b),
            param(&mut c),
            param(&mut rs),
            param(&mut d),
            param(&mut e),
            param(&mut f),
            param(&mut g),
            param(&mut pk),
            param(&mut pv),
            param(&mut pks),
            param(&mut pvs),
            param(&mut pp),
            param(&mut hh),
            param(&mut kk),
            param(&mut dd),
            param(&mut rr),
            param(&mut th),
            param(&mut ep),
            param(&mut cap),
        ];
        Self::go(&self.attn_prep8, s, Self::cfg((heads + 2 * kvh, ntok, 1), hd, 0), &mut p)
    }

    /// Q4-17b: [`Self::attn_sparse`] on FP8 K / V (`astral_q4_attn_sparse8`, then the same merge): `kc`, `vc` bytes and
    /// `ks`, `vs` scales as [`Self::attn_prep8`] writes them.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse8(
        &self,
        s: &Stream,
        q: &impl Dev<f32>,
        kc: &impl Dev<u8>,
        vc: &impl Dev<u8>,
        ks: &impl Dev<f32>,
        vs: &impl Dev<f32>,
        work: &mut impl DevMut<f32>,
        out: &mut impl DevMut<f32>,
        kept: &impl Dev<i32>,
        nkept: &impl Dev<i32>,
        k: u32,
        pos: &impl Dev<i32>,
        heads: u32,
        kvh: u32,
        c: u32,
        capacity: u32,
        ntok: u32,
    ) -> Result<()> {
        let nt = ntok as usize;
        if ntok == 0 || kvh == 0 || !heads.is_multiple_of(kvh) || c == 0 || capacity == 0 {
            return Err(invalid(format!("qwen4 attn_sparse8: heads {heads} kv {kvh} c {c}")));
        }
        let max_splits = sparse_max_splits(k);
        need("sparse8 q", q.dlen(), nt * (heads * Q4_HD) as usize)?;
        need("sparse8 k cache", kc.dlen(), (capacity * kvh * Q4_HD) as usize)?;
        need("sparse8 v cache", vc.dlen(), (capacity * kvh * Q4_HD) as usize)?;
        need("sparse8 k scales", ks.dlen(), (capacity * kvh) as usize)?;
        need("sparse8 v scales", vs.dlen(), (capacity * kvh) as usize)?;
        need("sparse8 workspace", work.dlen(), sparse_workspace(ntok, heads, max_splits))?;
        need("sparse8 out", out.dlen(), nt * (heads * Q4_HD) as usize)?;
        need("sparse8 kept", kept.dlen(), nt * k as usize)?;
        need("sparse8 nkept", nkept.dlen(), nt)?;
        let scale = 1.0 / (Q4_HD as f32).sqrt();
        let (mut pq, mut pk, mut pv, mut pks, mut pvs, mut pw, mut pke, mut pn) = (q.dptr(), kc.dptr(), vc.dptr(), ks.dptr(), vs.dptr(), work.dptr(), kept.dptr(), nkept.dptr());
        let (mut kk, mut pp, mut h, mut kv, mut sc, mut cc, mut cap, mut ms) = (k, pos.dptr(), heads, kvh, scale, c, capacity, max_splits);
        let mut p = [
            param(&mut pq),
            param(&mut pk),
            param(&mut pv),
            param(&mut pks),
            param(&mut pvs),
            param(&mut pw),
            param(&mut pke),
            param(&mut pn),
            param(&mut kk),
            param(&mut pp),
            param(&mut h),
            param(&mut kv),
            param(&mut sc),
            param(&mut cc),
            param(&mut cap),
            param(&mut ms),
        ];
        let hg = heads / kvh;
        if self.attn_mma && self.attn_ns > 1 && ntok > 16 && hg <= SPARSE_HG && c <= 4 {
            let groups = max_splits.div_ceil(self.attn_ns);
            let (mut mg, mut ns) = (groups, self.attn_ns);
            let mut p = [
                param(&mut pq),
                param(&mut pk),
                param(&mut pv),
                param(&mut pks),
                param(&mut pvs),
                param(&mut pw),
                param(&mut pke),
                param(&mut pn),
                param(&mut kk),
                param(&mut pp),
                param(&mut h),
                param(&mut kv),
                param(&mut sc),
                param(&mut cc),
                param(&mut cap),
                param(&mut mg),
                param(&mut ns),
            ];
            let fg = match (self.attn_kv1, self.attn_vt) {
                (true, 1) => &self.attn_sparse8_mma_g1t,
                (true, 2) => &self.attn_sparse8_mma_g1p,
                (true, 3) => &self.attn_sparse8_mma_g1u,
                (true, 8) => &self.attn_sparse8_mma_g1u_diag[0],
                (true, 9) => &self.attn_sparse8_mma_g1u_diag[1],
                (true, _) => &self.attn_sparse8_mma_g1,
                _ => &self.attn_sparse8_mma_g,
            };
            Self::go(fg, s, Self::cfg((kvh, groups, ntok), 128, 0), &mut p)?;
            let (mut pw, mut po, mut pn, mut pp, mut cc, mut cap, mut mg, mut ns) = (work.dptr(), out.dptr(), nkept.dptr(), pos.dptr(), c, capacity, groups, self.attn_ns);
            let mut p = [param(&mut pw), param(&mut po), param(&mut pn), param(&mut pp), param(&mut cc), param(&mut cap), param(&mut mg), param(&mut ns)];
            return Self::go(&self.attn_sparse_merge_g, s, Self::cfg((heads, ntok, 1), 256, 0), &mut p);
        }
        if self.attn_mma && ntok > 16 && hg <= SPARSE_HG && c <= 4 {
            Self::go(&self.attn_sparse8_mma, s, Self::cfg((kvh, max_splits, ntok), 128, 0), &mut p)?;
        } else if self.sparse_group && ntok > SPARSE_G_MIN_T && hg <= SPARSE_HG && c <= 4 {
            Self::go(&self.attn_sparse8_g, s, Self::cfg((kvh, max_splits, ntok), 128 * hg, 0), &mut p)?;
        } else {
            Self::go(&self.attn_sparse8, s, Self::cfg((heads, max_splits, ntok), 128, 0), &mut p)?;
        }
        let (mut pw, mut po, mut pn, mut pp, mut cc, mut cap, mut ms) = (work.dptr(), out.dptr(), nkept.dptr(), pos.dptr(), c, capacity, max_splits);
        let mut p = [param(&mut pw), param(&mut po), param(&mut pn), param(&mut pp), param(&mut cc), param(&mut cap), param(&mut ms)];
        Self::go(&self.attn_sparse_merge, s, Self::cfg((heads, ntok, 1), 256, 0), &mut p)
    }

    /// Softmax router top-k: `ids`, `w` (`[t][k]`) from `logits` (`[t][experts]`).
    #[allow(clippy::too_many_arguments)]
    pub fn router(&self, s: &Stream, logits: &impl Dev<f32>, experts: u32, k: u32, norm_topk: bool, ids: &mut impl DevMut<i32>, w: &mut impl DevMut<f32>, ntok: u32) -> Result<()> {
        if ntok == 0 || experts == 0 || experts > 1024 || k == 0 || k > ROUTER_MAX_K || k > experts {
            return Err(invalid(format!("qwen4 router: experts {experts} k {k}")));
        }
        let nt = ntok as usize;
        need("router logits", logits.dlen(), nt * experts as usize)?;
        need("router ids", ids.dlen(), nt * k as usize)?;
        need("router weights", w.dlen(), nt * k as usize)?;
        let (mut pl, mut e, mut kk, mut nm, mut pi, mut pw) = (logits.dptr(), experts, k, u32::from(norm_topk), ids.dptr(), w.dptr());
        let mut p = [param(&mut pl), param(&mut e), param(&mut kk), param(&mut nm), param(&mut pi), param(&mut pw)];
        let f = match experts {
            128 if self.fast_small => &self.router_r[0],
            256 if self.fast_small => &self.router_r[1],
            512 if self.fast_small => &self.router_r[2],
            _ => &self.router,
        };
        Self::go(f, s, Self::cfg((ntok, 1, 1), 32, 0), &mut p)
    }

    /// L1 (v3.0.425): whether [`Qwen4Ops::router_fused`] is on (`ASTRAL_Q4_ROUTER_FUSE=1` with fast_small).
    pub fn router_fuse(&self) -> bool {
        self.router_fuse && self.fast_small
    }

    /// L1 (v3.0.425): [`Qwen4Ops::router_fused`] picks the top k by warp reductions (`ASTRAL_Q4_ROUTER_FUSE=2`; the same bits).
    pub fn set_router_sel(&mut self, on: bool) {
        self.router_sel = on;
    }

    /// L1 (v3.0.425): the BF16 router GEMV `logits = m x` of [`crate::ops::Gemv::launch_ids`] on its warp-a-row kernel (the caller
    /// checks [`crate::ops::Gemv::bf16_warp_rows`]), [`Qwen4Ops::router`] on those logits and, with `q`, [`crate::ops::Gemv::quantize`]
    /// of `x` (rows `m.k` apart) in one launch (`astral_q4_router_fused_r{4,8,16}`): the same logits, ids, weights and int8 rows.
    /// At most 8 tokens; `cnt` is one u32 that is 0 between launches (the kernel's last block sets it back).
    #[allow(clippy::too_many_arguments)]
    pub fn router_fused(
        &self,
        s: &Stream,
        m: &GemvMatrix,
        x: &impl Dev<f32>,
        logits: &mut impl DevMut<f32>,
        k: u32,
        norm_topk: bool,
        ids: &mut impl DevMut<i32>,
        w: &mut impl DevMut<f32>,
        ntok: u32,
        cnt: &mut impl DevMut<u32>,
        q: Option<&mut QAct>,
    ) -> Result<()> {
        let experts = m.n;
        let sel = if self.router_sel { 3 } else { 0 };
        let f = match experts {
            128 => &self.router_fused[sel],
            256 => &self.router_fused[sel + 1],
            512 => &self.router_fused[sel + 2],
            _ => return Err(invalid(format!("qwen4 router_fused: {experts} experts"))),
        };
        if !(1..=8).contains(&ntok) || m.ty != GemvType::Bf16 || m.n_mats != 1 || m.mat_scale.is_some() || !m.k.is_multiple_of(32) || m.k / 32 > experts || k == 0 || k > ROUTER_MAX_K || k > experts {
            return Err(invalid(format!("qwen4 router_fused: {:?} x{} {experts} x {}, k {k}, {ntok} tokens", m.ty, m.n_mats, m.k)));
        }
        let nt = ntok as usize;
        need("router_fused x", x.dlen(), nt * m.k as usize)?;
        need("router_fused logits", logits.dlen(), nt * experts as usize)?;
        need("router_fused ids", ids.dlen(), nt * k as usize)?;
        need("router_fused weights", w.dlen(), nt * k as usize)?;
        need("router_fused counter", cnt.dlen(), 1)?;
        let (mut qq, mut qd, mut qh) = match q {
            Some(q) if q.k == m.k => q.planes_for(ntok)?,
            Some(q) => return Err(invalid(format!("qwen4 router_fused: activations of {} values for a router over {}", q.k, m.k))),
            None => (0, 0, 0),
        };
        let (mut pw, mut px, mut xs, mut pl, mut e, mut kd) = (m.qs.device_ptr(), x.dptr(), m.k, logits.dptr(), experts, m.k);
        let (mut kk, mut nm, mut pi, mut pr, mut pc) = (k, u32::from(norm_topk), ids.dptr(), w.dptr(), cnt.dptr());
        let mut p = [
            param(&mut pw),
            param(&mut px),
            param(&mut xs),
            param(&mut pl),
            param(&mut e),
            param(&mut kd),
            param(&mut kk),
            param(&mut nm),
            param(&mut pi),
            param(&mut pr),
            param(&mut pc),
            param(&mut qq),
            param(&mut qd),
            param(&mut qh),
        ];
        Self::go(f, s, Self::cfg((experts / 8, ntok, 1), 256, 0), &mut p)
    }

    /// Q4-14: `out[r]` = the greedy choice of row `r` of `rows` rows of `n` logits (`stride` apart): the first
    /// index of the largest, as the host's `argmax` (a NaN never wins; nothing above -inf gives 0).
    pub fn argmax_rows(&self, s: &Stream, x: &impl Dev<f32>, n: u32, stride: usize, out: &mut impl DevMut<i32>, rows: u32) -> Result<()> {
        if rows == 0 || n == 0 || n as usize > stride || stride > u32::MAX as usize {
            return Err(invalid(format!("qwen4 argmax_rows: {rows} rows of {n} (stride {stride})")));
        }
        need("argmax_rows x", x.dlen(), (rows as usize - 1) * stride + n as usize)?;
        need("argmax_rows out", out.dlen(), rows as usize)?;
        let (mut px, mut nn, mut st, mut po) = (x.dptr(), n, stride as u32, out.dptr());
        let mut p = [param(&mut px), param(&mut nn), param(&mut st), param(&mut po)];
        Self::go(&self.argmax_rows, s, Self::cfg((rows, 1, 1), 1024, 0), &mut p)
    }

    /// Q4-21: [`Qwen4Ops::argmax_rows`], through `astral_q4_argmax_part` and `_fin` when ARGMAX_MB is on and `part` holds
    /// `rows * ARGMAX_MB_P * 2` values (the same choices).
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_mb(&self, s: &Stream, x: &impl Dev<f32>, n: u32, stride: usize, part: &mut impl DevMut<u32>, out: &mut impl DevMut<i32>, rows: u32) -> Result<()> {
        if !self.argmax_mb || part.dlen() < (rows * ARGMAX_MB_P * 2) as usize {
            return self.argmax_rows(s, x, n, stride, out, rows);
        }
        if rows == 0 || n == 0 || n as usize > stride || stride > u32::MAX as usize {
            return Err(invalid(format!("qwen4 argmax_rows_mb: {rows} rows of {n} (stride {stride})")));
        }
        need("argmax_rows x", x.dlen(), (rows as usize - 1) * stride + n as usize)?;
        need("argmax_rows out", out.dlen(), rows as usize)?;
        let (mut px, mut nn, mut st, mut pp) = (x.dptr(), n, stride as u32, part.dptr());
        let mut p = [param(&mut px), param(&mut nn), param(&mut st), param(&mut pp)];
        Self::go(&self.argmax_part, s, Self::cfg((ARGMAX_MB_P, rows, 1), 256, 0), &mut p)?;
        let (mut pp, mut np, mut po) = (part.dptr(), ARGMAX_MB_P, out.dptr());
        let mut p = [param(&mut pp), param(&mut np), param(&mut po)];
        Self::go(&self.argmax_fin, s, Self::cfg((rows, 1, 1), 128, 0), &mut p)
    }

    /// Q4-21 (`ASTRAL_Q4_GPU_SAMPLE`): per row `r` of `rows` rows of `n` logits (`stride` apart; skipped when `spans[r] < 0`),
    /// `out[2r]` = the bits of its largest finite logit `m` (-inf when none), `out[2r + 1]` = how many finite logits lie in
    /// `[m - spans[r], m]` (can pass `cap`), and the first `min(count, cap)` as {index, logit bits} pairs, unordered, at
    /// `2 rows + 2 cap r`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_cand(&self, s: &Stream, x: &impl Dev<f32>, n: u32, stride: usize, spans: &impl Dev<f32>, cap: u32, out: &mut impl DevMut<u32>, rows: u32) -> Result<()> {
        if rows == 0 || n == 0 || cap == 0 || n as usize > stride || stride > u32::MAX as usize {
            return Err(invalid(format!("qwen4 sample_cand: {rows} rows of {n} (stride {stride}), cap {cap}")));
        }
        need("sample_cand x", x.dlen(), (rows as usize - 1) * stride + n as usize)?;
        need("sample_cand spans", spans.dlen(), rows as usize)?;
        need("sample_cand out", out.dlen(), 2 * rows as usize * (1 + cap as usize))?;
        let (mut px, mut nn, mut st, mut ps, mut c, mut po) = (x.dptr(), n, stride as u32, spans.dptr(), cap, out.dptr());
        let mut p = [param(&mut px), param(&mut nn), param(&mut st), param(&mut ps), param(&mut c), param(&mut po)];
        Self::go(&self.sample_cand, s, Self::cfg((rows, 1, 1), 1024, 0), &mut p)
    }

    /// S4-a (`ASTRAL_Q4_SAMPLE_SEL`): [`Qwen4Ops::sample_cand`] for `rows` rows with one `span`, plus the host's top_k narrowing,
    /// in five launches and no host step. Per row `r`: `out[3r]` = the bits of its largest finite logit `m` (-inf when none),
    /// `out[3r + 1]` = how many candidates it has (`u32::MAX` when more than `cap`), `out[3r + 2]` = where its {index, logit
    /// bits} pairs start, counted in pairs from `out[3 rows]` (rows in order, unordered within a row). A row's candidates are its
    /// finite logits in `[m - span, m]` when at most `cap`; otherwise, with `0 < k <= cap`, its finite logits at or above its
    /// k-th largest (which lie in the span). `sel` holds [`sample_sel_scratch`] values.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_sel(&self, s: &Stream, x: &impl Dev<f32>, n: u32, stride: usize, span: f32, cap: u32, k: u32, sel: &mut impl DevMut<u32>, out: &mut impl DevMut<u32>, rows: u32) -> Result<()> {
        if rows == 0 || n == 0 || cap == 0 || n as usize > stride || stride > u32::MAX as usize || span.is_nan() || span < 0.0 {
            return Err(invalid(format!("qwen4 sample_sel: {rows} rows of {n} (stride {stride}), cap {cap}, span {span}")));
        }
        need("sample_sel x", x.dlen(), (rows as usize - 1) * stride + n as usize)?;
        need("sample_sel scratch", sel.dlen(), sample_sel_scratch(rows as usize))?;
        need("sample_sel out", out.dlen(), rows as usize * (3 + 2 * cap as usize))?;
        let grid = || Self::cfg((SAMPLE_SEL_B, rows, 1), 256, 0);
        // The first kernel may follow a graph on the stream: it waits for all of it (no programmatic start), the others chain as usual.
        let pdl = s.context().set_pdl(false);
        let first = |r: Result<()>| {
            s.context().set_pdl(pdl);
            r
        };
        let (mut px, mut nn, mut st, mut sp, mut c, mut kk, mut ps, mut po) = (x.dptr(), n, stride as u32, span, cap, k, sel.dptr(), out.dptr());
        first(Self::go(&self.sel_max, s, grid(), &mut [param(&mut px), param(&mut nn), param(&mut st), param(&mut ps)]))?;
        Self::go(&self.sel_count, s, grid(), &mut [param(&mut px), param(&mut nn), param(&mut st), param(&mut sp), param(&mut ps)])?;
        for pass in 1..=3u32 {
            let mut pp = pass;
            Self::go(&self.sel_pass, s, grid(), &mut [param(&mut px), param(&mut nn), param(&mut st), param(&mut sp), param(&mut c), param(&mut kk), param(&mut pp), param(&mut ps)])?;
        }
        Self::go(&self.sel_thresh, s, grid(), &mut [param(&mut px), param(&mut nn), param(&mut st), param(&mut sp), param(&mut c), param(&mut kk), param(&mut ps)])?;
        Self::go(&self.sel_emit, s, grid(), &mut [param(&mut px), param(&mut nn), param(&mut st), param(&mut c), param(&mut ps), param(&mut po)])
    }

    /// Q4-21: with `on` [`Qwen4Ops::argmax_rows_mb`] picks over ARGMAX_MB_P blocks per row (the same choices).
    pub fn set_argmax_mb(&mut self, on: bool) {
        self.argmax_mb = on;
    }

    /// `xr[t * k + j] = x[t]` (rows of `dim`).
    pub fn rep_rows(&self, s: &Stream, x: &impl Dev<f32>, xr: &mut impl DevMut<f32>, dim: u32, k: u32, ntok: u32) -> Result<()> {
        need("rep x", x.dlen(), (ntok * dim) as usize)?;
        need("rep out", xr.dlen(), (ntok * k * dim) as usize)?;
        let (mut px, mut pr, mut d, mut kk) = (x.dptr(), xr.dptr(), dim, k);
        let mut p = [param(&mut px), param(&mut pr), param(&mut d), param(&mut kk)];
        Self::go(&self.rep_rows, s, Self::cfg((dim.div_ceil(256), ntok * k, 1), 256, 0), &mut p)
    }

    /// `out[r][i] = silu(gu[r][i]) * gu[r][n + i]` for `rows` rows `gu_stride` apart.
    pub fn swiglu(&self, s: &Stream, gu: &impl Dev<f32>, gu_stride: usize, n: u32, out: &mut impl DevMut<f32>, rows: u32) -> Result<()> {
        if rows == 0 || gu_stride < 2 * n as usize {
            return Err(invalid(format!("qwen4 swiglu: n {n} stride {gu_stride}")));
        }
        need("swiglu in", gu.dlen(), (rows as usize - 1) * gu_stride + 2 * n as usize)?;
        need("swiglu out", out.dlen(), (rows * n) as usize)?;
        let (mut pg, mut gs, mut nn, mut po) = (gu.dptr(), gu_stride as u32, n, out.dptr());
        let mut p = [param(&mut pg), param(&mut gs), param(&mut nn), param(&mut po)];
        Self::go(&self.swiglu, s, Self::cfg((n.div_ceil(256), rows, 1), 256, 0), &mut p)
    }

    /// `out[t] = sum_j w[t][j] y[t k + j] + sigmoid(sg[t * sg_stride]) sy[t]` (L4: `y` f16 when it holds u16, `ASTRAL_Q4_PF_Y16`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine<Y: DeviceCopy>(
        &self,
        s: &Stream,
        y: &impl Dev<Y>,
        w: &impl Dev<f32>,
        k: u32,
        sy: &impl Dev<f32>,
        sg: &impl Dev<f32>,
        sg_stride: usize,
        out: &mut impl DevMut<f32>,
        dim: u32,
        ntok: u32,
    ) -> Result<()> {
        let nt = ntok as usize;
        if ntok == 0 || sg_stride == 0 {
            return Err(invalid("qwen4 moe_combine: need tokens and a shared-gate stride".into()));
        }
        need("combine y", y.dlen(), nt * (k * dim) as usize)?;
        need("combine w", w.dlen(), nt * k as usize)?;
        need("combine shared", sy.dlen(), nt * dim as usize)?;
        need("combine shared gate", sg.dlen(), (nt - 1) * sg_stride + 1)?;
        need("combine out", out.dlen(), nt * dim as usize)?;
        let (mut py, mut pw, mut kk, mut ps, mut pg, mut gs, mut po, mut d) = (y.dptr(), w.dptr(), k, sy.dptr(), sg.dptr(), sg_stride as u32, out.dptr(), dim);
        let mut p = [param(&mut py), param(&mut pw), param(&mut kk), param(&mut ps), param(&mut pg), param(&mut gs), param(&mut po), param(&mut d)];
        let f = if bf16_streams::<Y>("moe_combine y")? { &self.moe_combine_y16 } else { &self.moe_combine };
        Self::go(f, s, Self::cfg((dim.div_ceil(256), ntok, 1), 256, 0), &mut p)
    }
    /// Q4-13: copies `width` values of each of `ntok` rows, `src` rows `src_stride` apart to `dst` rows
    /// `dst_stride` apart (a column block of a wider row).
    #[allow(clippy::too_many_arguments)]
    pub fn copy_cols(&self, s: &Stream, src: &impl Dev<f32>, src_stride: usize, dst: &mut impl DevMut<f32>, dst_stride: usize, width: u32, ntok: u32) -> Result<()> {
        let w = width as usize;
        if ntok == 0 || width == 0 || src_stride < w || dst_stride < w {
            return Err(invalid(format!("qwen4 copy_cols: {ntok} rows of {width}, strides {src_stride} / {dst_stride}")));
        }
        let last = ntok as usize - 1;
        need("copy_cols src", src.dlen(), last * src_stride + w)?;
        need("copy_cols dst", dst.dlen(), last * dst_stride + w)?;
        let (mut ps, mut ss, mut pd, mut ds, mut ww) = (src.dptr(), src_stride as u32, dst.dptr(), dst_stride as u32, width);
        let mut p = [param(&mut ps), param(&mut ss), param(&mut pd), param(&mut ds), param(&mut ww)];
        Self::go(&self.copy_cols, s, Self::cfg((width.div_ceil(256), ntok, 1), 256, 0), &mut p)
    }

    /// Q4-13: the DFlash2 draft's block attention (`astral_q4d_attn`). Query row `t` of `nblk`
    /// (`q_stride` apart, head `h` at `h * 128`) sits at position `p = pos[0] + t` and reads the keys
    /// at positions `[p + 1 - window, p]` (causal inside the block, each row its own sliding window);
    /// position `j` is row `j % rows` of `kc` / `vc` (`[rows][kv_heads * 128]`, f32), so `rows` must
    /// hold a window and the block. `out` is `[nblk][heads * 128]`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_attn(
        &self,
        s: &Stream,
        q: &impl Dev<f32>,
        q_stride: u32,
        kc: &impl Dev<f32>,
        vc: &impl Dev<f32>,
        out: &mut impl DevMut<f32>,
        pos: &impl Dev<i32>,
        nblk: u32,
        heads: u32,
        kv_heads: u32,
        window: u32,
        rows: u32,
    ) -> Result<()> {
        const HD: u32 = 128;
        if nblk == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || window == 0 || rows < window + nblk || q_stride < heads * HD || !q_stride.is_multiple_of(4) {
            return Err(invalid(format!("qwen4 draft_attn: {nblk} rows, {heads} / {kv_heads} heads, window {window}, {rows} cache rows, q stride {q_stride}")));
        }
        need("draft_attn q", q.dlen(), (nblk - 1) as usize * q_stride as usize + (heads * HD) as usize)?;
        need("draft_attn kc", kc.dlen(), (rows * kv_heads * HD) as usize)?;
        need("draft_attn vc", vc.dlen(), (rows * kv_heads * HD) as usize)?;
        need("draft_attn out", out.dlen(), (nblk * heads * HD) as usize)?;
        need("draft_attn pos", pos.dlen(), 1)?;
        let (mut pq, mut qs, mut pk, mut pv, mut po, mut pp) = (q.dptr(), q_stride, kc.dptr(), vc.dptr(), out.dptr(), pos.dptr());
        let (mut h, mut kh, mut win, mut r, mut sc) = (heads, kv_heads, window, rows, 1.0f32 / (HD as f32).sqrt());
        let mut p = [param(&mut pq), param(&mut qs), param(&mut pk), param(&mut pv), param(&mut po), param(&mut pp), param(&mut h), param(&mut kh), param(&mut win), param(&mut r), param(&mut sc)];
        Self::go(&self.draft_attn, s, Self::cfg((nblk, heads, 1), 32 * 16, 0), &mut p)
    }

    /// L1 (v3.0.422): floats of [`Qwen4Ops::draft_attn_split`]'s `part` for `nblk` rows of `heads` query heads.
    pub fn draft_attn_part_len(nblk: u32, heads: u32) -> usize {
        (nblk * heads) as usize * 16 * (4 + 128)
    }

    /// L1 (v3.0.422, `ASTRAL_Q4_DRAFT_ATTN2=1`): [`Qwen4Ops::draft_attn`] bit for bit in two launches: `astral_q4d_attn_part`
    /// (each of `astral_q4d_attn`'s 16 warps for all query heads of a KV head in one block, loading and scoring 8 keys before
    /// their in-order softmax updates) and `astral_q4d_attn_merge`. `part` holds [`Qwen4Ops::draft_attn_part_len`] floats;
    /// at most 8 query heads per KV head.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_attn_split(
        &self,
        s: &Stream,
        q: &impl Dev<f32>,
        q_stride: u32,
        kc: &impl Dev<f32>,
        vc: &impl Dev<f32>,
        part: &mut impl DevMut<f32>,
        out: &mut impl DevMut<f32>,
        pos: &impl Dev<i32>,
        nblk: u32,
        heads: u32,
        kv_heads: u32,
        window: u32,
        rows: u32,
    ) -> Result<()> {
        const HD: u32 = 128;
        if nblk == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || heads / kv_heads > 8 || window == 0 || rows < window + nblk || q_stride < heads * HD || !q_stride.is_multiple_of(4) {
            return Err(invalid(format!("qwen4 draft_attn_split: {nblk} rows, {heads} / {kv_heads} heads, window {window}, {rows} cache rows, q stride {q_stride}")));
        }
        need("draft_attn_split q", q.dlen(), (nblk - 1) as usize * q_stride as usize + (heads * HD) as usize)?;
        need("draft_attn_split kc", kc.dlen(), (rows * kv_heads * HD) as usize)?;
        need("draft_attn_split vc", vc.dlen(), (rows * kv_heads * HD) as usize)?;
        need("draft_attn_split part", part.dlen(), Self::draft_attn_part_len(nblk, heads))?;
        need("draft_attn_split out", out.dlen(), (nblk * heads * HD) as usize)?;
        need("draft_attn_split pos", pos.dlen(), 1)?;
        let (mut pq, mut qs, mut pk, mut pv, mut pw, mut pp) = (q.dptr(), q_stride, kc.dptr(), vc.dptr(), part.dptr(), pos.dptr());
        let (mut h, mut kh, mut win, mut r, mut sc) = (heads, kv_heads, window, rows, 1.0f32 / (HD as f32).sqrt());
        let mut p = [param(&mut pq), param(&mut qs), param(&mut pk), param(&mut pv), param(&mut pw), param(&mut pp), param(&mut h), param(&mut kh), param(&mut win), param(&mut r), param(&mut sc)];
        Self::go(&self.draft_attn_part, s, Self::cfg((16, nblk, kv_heads), 256, 0), &mut p)?;
        let (mut pw, mut po, mut h) = (part.dptr(), out.dptr(), heads);
        let mut p = [param(&mut pw), param(&mut po), param(&mut h)];
        Self::go(&self.draft_attn_merge, s, Self::cfg((nblk, heads, 1), HD, 0), &mut p)
    }

    /// L1 (v3.0.422, `ASTRAL_Q4_DRAFT_VOCAB`): `ids[i] = map[ids[i]]` for the first `n` ids that index `map` (candidates over a
    /// subset of the LM head's rows back to token ids).
    pub fn draft_remap(&self, s: &Stream, ids: &mut impl DevMut<i32>, map: &impl Dev<i32>, n: u32) -> Result<()> {
        need("draft_remap ids", ids.dlen(), n as usize)?;
        if n == 0 || map.dlen() == 0 {
            return Err(invalid(format!("qwen4 draft_remap: {n} ids, map of {}", map.dlen())));
        }
        let (mut pi, mut pm, mut nn, mut mm) = (ids.dptr(), map.dptr(), n, map.dlen() as u32);
        let mut p = [param(&mut pi), param(&mut pm), param(&mut nn), param(&mut mm)];
        Self::go(&self.draft_remap, s, Self::cfg((n.div_ceil(128), 1, 1), 128, 0), &mut p)
    }
}
