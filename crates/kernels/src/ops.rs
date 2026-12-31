// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Typed launchers. Each validates sizes before launching, so a safe caller cannot
//! make a kernel read or write out of bounds.

use crate::KernelRegistry;
use astral_core::{AstralError, Result};
use astral_gpu::{param, Dev, DevMut, DeviceBuffer, DeviceCopy, DevicePtr, Function, LaunchConfig, Stream};

mod basic;
mod dense;
mod ids;
mod items;
mod matrix;
mod mix;
mod work;
pub use basic::*;
pub use dense::IqS8Policy;
pub use matrix::*;
pub use work::*;

const BASIC: &str = "p0_basic";

/// L4 (`ASTRAL_Q4_PF_F16S`): whether residual-stream values of type `T` are f16 (2 bytes) rather than f32 (4 bytes).
fn f16_streams<T>(what: &str) -> Result<bool> {
    match std::mem::size_of::<T>() {
        4 => Ok(false),
        2 => Ok(true),
        n => Err(invalid(format!("{what}: {n}-byte stream values"))),
    }
}

fn invalid(msg: String) -> AstralError {
    AstralError::Invalid(msg)
}

/// `astral_gemv_{f32,bf16,q8_0,nvfp4}(qs, aux, x, y, N, K, mat_qs, mat_aux, x_stride, ids, mat_scale, n_mats)`.
pub struct Gemv {
    /// [`GemvType`]'s order: f32, bf16, q8_0, nvfp4, then the seven IQ types (Q4-17Q H2a) and Q4_K.
    f: [Function; 12],
    /// L1 (v3.0.427): `astral_gemv_nvfp4_tc` for [`GemvMatrix::tc_head`] matrices.
    head_tc: Function,
    head_scatter: Function,
    /// int8-activation (dp4a) kernels for Q8_0 and NVFP4, and the activation quantiser.
    fq: [Function; 2],
    fq_r1: Function,
    /// Shared-memory NVFP4 GEMV, 1 / 2 / 4 rows per warp.
    fq_s: [Function; 3],
    fq_mx: Function,
    fq_mx_w: [Function; 2],
    quant: Function,
    /// Block-per-row F32 / BF16 kernels for short, wide matrices.
    rb: [Function; 2],
    multi: Function,
    /// [`Gemv::launch_q_multi_t`] for 2..=8 tokens (index T - 2).
    multi_t: Vec<Function>,
    multi_mma: Function,
    /// Small batches (2..=8 tokens) on tensor cores rather than dp4a ([`Gemv::small_mma`]).
    small_mma: bool,
    items: [Function; 2],
    /// K25: the decode (one row per item) form of the NVFP4 `items` kernel.
    items1: Function,
    mma: [Function; 2],
    mma2: [Function; 2],
    mma3: [Function; 2],
    /// Q4-17Q H2b step 2: `astral_gemm_<iq>_mma` in [`GemvType`]'s IQ order (f16 activations only).
    mma_iq: [Function; 7],
    /// Q4-21: `astral_gemm_{iq2_xxs,iq3_xxs,iq3_s}_s8` and whether [`Gemv::launch_mma`] runs those IQ experts on them
    /// (`ASTRAL_Q4_IQ_S8=1`, opt-in: int8 activations).
    iq_s8_fn: [Function; 3],
    iq_s8_policy: IqS8Policy,
    /// Q4-21 (ASTRAL_Q4_IQ_T128=1): the IQ int8 kernels over work items of up to 128 tokens ([`Gemv::iq_s8_tok`]).
    iq_s8_t128_fn: [Function; 3],
    /// Q4-21 (ASTRAL_Q4_IQ_RAW=1, with ASTRAL_Q4_IQ_T128): `astral_gemm_*_s8_t128r`, the raw blocks copied to shared memory by
    /// coalesced cp.async before decoding (the same bits).
    iq_s8_t128r_fn: [Function; 8],
    /// Q4-21 (`ASTRAL_Q4_IQ_W8=1`, with IQ_RAW): `astral_gemm_*_s8_t128w`, the t128r kernels on 8 warps (256 threads; the same bits).
    iq_s8_t128w_fn: [Function; 8],
    iq_w8: bool,
    /// Q4-21 (`ASTRAL_Q4_IQ_SWQ`): `astral_gemm_*_s8_t128s`, t128w on a gate_up matrix with SwiGLU + quantise in the epilogue.
    iq_s8_t128s_fn: [Function; 8],
    /// Q4-17Q H2b step 2 (default on; `ASTRAL_Q4_IQ_MMA=0` turns it off): whether P1 prefill runs IQ experts on
    /// [`Gemv::launch_mma`] (lossy, as P1) rather than the sorted GEMV.
    iq_mma: bool,
    mma4: Function,
    mma4_situ: Function,
    mma5: Function,
    wgmma: Function,
    wgmma2: Function,
    zero: Function,
    sum_splits: Function,
    /// K22-E: dense Q8_0 prefill GEMM on the 128 x 128 tile.
    q8_mma4: Function,
    /// K22-N2: the f16-accumulating forms of `mma4` and `mma4_situ` (used when `f16acc` is set) and of `q8_mma4`
    /// (used when `f16acc_q8` is set).
    mma4h: Function,
    mma4h_situ: Function,
    q8_mma4h: Function,
    /// K22-N2c: `mma4h` / `mma4h_situ` flushing every 32 k, used when `f16acc_fp4_32` is set (ASTRAL_F16ACC=fp4h32).
    mma4h32: Function,
    mma4h32_situ: Function,
    f16acc: bool,
    f16acc_q8: bool,
    f16acc_fp4_32: bool,
    /// Workspace for deterministic split-K in [`Gemv::launch_mma`] ([`Gemv::reserve_split_workspace`]).
    split_ws: Option<astral_gpu::DeviceBuffer<f32>>,
    /// [`Gemv::set_launch_invariant`].
    launch_invariant: bool,
    /// PW-04: the shared-matrix BF16 kernels, 2 / 4 / 8 slots per warp, and when they are used ([`Gemv::set_shared_rows`]).
    shared: [Function; 3],
    /// Q4-17a2: the same for Q8_0 with f32 activations (`astral_gemv_q8_0_x{2,4,8}`).
    shared_q8: [Function; 3],
    /// Q4-17V: `astral_gemv_q8_0_x{2,4,8}r{2,4}` (2 and 4 rows per warp), used for matrices of at least `q8_rows_min_n`
    /// rows when `q8_rows` is 2 or 4 (`ASTRAL_Q8_WARP_ROWS`, default 1; `ASTRAL_Q8_WARP_ROWS_MIN_N`, default 4096).
    shared_q8_r: [[Function; 3]; 2],
    /// L4 (v3.0.435): the six-bit forms of `f[2]`, `shared_q8` and `shared_q8_r` (`astral_gemv_q6{,_x*,_x*r*}`), the unpack
    /// `astral_q6_to_q8`, and the per-stream Q8_0 workspaces of [`Gemv::q6_planes`].
    f_q6: Function,
    shared_q6: [Function; 3],
    shared_q6_r: [[Function; 3]; 2],
    q6_to_q8: Function,
    q6_ws: std::sync::Mutex<Vec<(usize, DeviceBuffer<u8>)>>,
    q6_cap: std::sync::atomic::AtomicUsize,
    q8_rows: u32,
    q8_rows_min_n: u32,
    shared_rows: u32,
    shared_min_n: u32,
    /// Q4-14b: `astral_gemv_nvfp4_grouped` and whether [`Gemv::launch_ids_grouped`] uses it ([`Gemv::set_moe_group`]).
    grouped: Function,
    moe_group: bool,
    /// Q4-14c: `astral_moe_sort_slots`, `astral_gemv_nvfp4_sorted` and whether the MoE uses them (`ASTRAL_MOE_SORT`, [`Gemv::moe_sort`]).
    sort_slots: Function,
    sorted: Function,
    /// Q4-17Q H2b step 1: `astral_gemv_<iq>_grouped` / `_sorted` in [`GemvType`]'s IQ order (bits of `astral_gemv_<iq>`).
    grouped_iq: [Function; 8],
    /// L1 (v3.0.421): `astral_gemv_<iq>_mrx{0,1,2}` and whether [`Gemv::launch_ids_grouped`] uses them (`ASTRAL_Q4_IQ_MRX=1`).
    grouped_iq_mrx: [[Function; 3]; 8],
    iq_mrx: bool,
    /// L1 (v3.0.425, B class): `astral_gemv_iq3_xxs_dq` / `_iq3_s_dq` / `_iq4_xs_dq`, `astral_gemv_q4_k_dq` and whether the MoE may use them (`ASTRAL_Q4_IQ_DQ=1`).
    dq_iq: [Function; 4],
    iq_dq: bool,
    /// L4 (v3.0.436, A class): `astral_gemv_iq3_s_dq3{a,b,c}` (the dq bits, fewer instructions) and whether
    /// [`Gemv::launch_ids_dq`] uses them for IQ3_S (`ASTRAL_Q4_IQ_DQ3=1`).
    dq3_iq3s: [Function; 3],
    iq_dq3: bool,
    sorted_iq: [Function; 8],
    moe_sort: bool,
    /// Q4-14d: `astral_gemm_bf16_tf32`, `astral_moe_mma_items` and which P1 prefill paths are on ([`Gemv::set_p1_prefill`]).
    tf32: Function,
    tf32_s: Function,
    /// Q4-17a: `astral_gemm_q8_0_tf32` (and `_s`), [`Gemv::launch_tf32`] for a Q8_0 matrix.
    tf32q: Function,
    tf32q_s: Function,
    /// M4-C: `astral_gemm_q8_0_f16` (and `_s`), and whether [`Gemv::launch_tf32`] takes them for a Q8_0 matrix
    /// ([`Gemv::set_q8_f16`]).
    f16q: Function,
    f16q_s: Function,
    /// L4 (v3.0.435): `astral_gemm_q6_f16{,_s}`, the f16 GEMMs on six-bit rows (no unpacked copy).
    f16q6: [Function; 2],
    /// L4 (v3.0.442, B class): `astral_gemv_q6_mma`, six-bit dense rows on tensor cores for launches of at most 8 tokens.
    q6_mma: Function,
    /// L4 (v3.0.445, B class): `astral_gemv_bf16_mma`, bf16 rows on tensor cores for launches of at most 8 tokens.
    bf16_mma: Function,
    /// L4 (v3.0.478, A class, `ASTRAL_Q4_Q6MMA_PIPE=1`): `astral_gemv_q6_mma_p`, the 8-warp form's bits with the rows and x staged
    /// [`Q6P_STAGES`] chunks deep, for matrices of fewer than [`Q6P_MAX_BLOCKS`] row blocks.
    q6_mma_p: Function,
    q6_mma_pipe: bool,
    q8_f16: bool,
    /// Q4-21: `astral_gemm_q8_0_f16_l` (128 x 128 tiles, the same bits as `astral_gemm_q8_0_f16`) and whether f16 launches of at
    /// least 256 rows take it (`ASTRAL_Q4_GEMM_L=1`, opt-in).
    f16q_l: Function,
    q8_l: bool,
    /// Q4-21: `astral_gemm_bf16_f16_l` and whether BF16 launches of more than 16 rows take it (`ASTRAL_Q4_BF16_L=1`, opt-in,
    /// P1: f16 mma instead of TF32).
    bf16_l_fn: Function,
    bf16_l: bool,
    /// Q4-21: `astral_gemm_bf16_f16_m` (64 x 64 tiles, the same bits) and whether those BF16_L launches whose 128 x 128 grid has
    /// fewer than 128 blocks take it (`ASTRAL_Q4_BF16_M=1`, opt-in).
    bf16_m_fn: Function,
    bf16_m: bool,
    /// Q4-21: `astral_gemm_q8_0_s8_l` and whether Q8_0 launches of at least 256 rows and 1,024 outputs take it
    /// (`ASTRAL_Q4_DENSE_S8=1`, opt-in, P1: int8 activations, P0's bits), with the activations' workspace
    /// ([`Gemv::reserve_s8_workspace`]: the planes and the values they hold).
    s8_l_fn: Function,
    /// Q4-21 (`ASTRAL_Q4_S8_SC=1`): `astral_gemm_q8_0_s8_lc`, s8_l with the scales of eight stages read at once (same bits; K % 256).
    s8_lc_fn: Function,
    s8_sc: bool,
    /// Q4-21 (`ASTRAL_Q4_S8_LW=1` / `2` / `4`): `astral_gemm_q8_0_s8_lw` / `_lw2` (128 registers) / `_lw4` (128-byte runs,
    /// dynamic shared memory), s8_lc with 64- or 128-byte row runs per stage (same bits; K % 256); 0 = off.
    s8_lw_fn: [Function; 3],
    /// L4 (v3.0.435): `astral_gemm_q6_s8_lw`, `s8_lw_fn[0]` on six-bit rows (no unpacked copy).
    s8_lw_q6: Function,
    /// Q4-21 (`ASTRAL_Q4_S8_LW=5` / `6`): `astral_gemm_q8_0_s8_lwn`, s8_lw on 128 x 256 tiles (the same bits), for n >= 2048 (5) or every n (6).
    s8_lwn_fn: Function,
    s8_lw: u8,
    dense_s8: bool,
    s8_ws: std::sync::Mutex<Option<(QAct, usize)>>,
    /// Q4-21 (`ASTRAL_Q4_MIX_Q`): counts the fills of `s8_ws`, so that [`Gemv::launch_s8_filled`] can tell its fill was not replaced.
    s8_fills: std::sync::atomic::AtomicU64,
    /// Q4-21 (`ASTRAL_Q4_MIX_Q`): `astral_q4_hc_mix_mma{,2}{,n}q`, indexed `2 * norm + mix2`.
    hc_mix_mma_q: [Function; 4],
    /// Q4-21: `astral_q4_hc_mix_mma` ([`Gemv::hc_mix_mma`]).
    hc_mix_mma: Function,
    /// Q4-21 (`ASTRAL_Q4_HC_MIX2=1`): `astral_q4_hc_mix_mma2`, the same kernel at two blocks per SM (the same bits).
    hc_mix_mma2: Function,
    hc_mix2: bool,
    /// Q4-21 (`ASTRAL_Q4_HC_MIX64=1`): the MIX_Q mix in 64-row blocks (`astral_q4_hc_mix_mma64q` / `_mma64nq`).
    hc_mix64: bool,
    hc_mix_mma64q: [Function; 2],
    /// Q4-21 (`ASTRAL_Q4_HC_LAZY`): `astral_q4_hc_mix_mma_n` / `_mma2n` and `astral_gemm_bf16_f16_mn`, on streams normalised as read.
    hc_mix_mma_n: [Function; 2],
    bf16_mn_fn: Function,
    /// Q4-21 (`ASTRAL_Q4_BF16_MW=1` / `2` / `3`): `astral_gemm_bf16_f16_mw` / `_mwr` (row tiles from the last down) / `_mw3` (3-stage
    /// cp.async weights), bf16_mn with 32 rows x every output (n <= 320) per block (same bits); 0 = off.
    bf16_mw_fn: [Function; 4],
    bf16_mw: u8,
    /// L4 (`ASTRAL_Q4_PF_F16S`): on f16 residual streams, `astral_gemm_bf16_f16_mnh` / `_mwh` / `_mwrh` and the lazy mixes
    /// `astral_q4_hc_mix_mma_nh` / `_mma2nh`, `_mma_nqh` / `_mma2nqh` and `_mma64nqh`.
    bf16_mnh_fn: Function,
    bf16_mwh_fn: [Function; 2],
    hc_mix_mma_nh: [Function; 2],
    hc_mix_mma_nqh: [Function; 2],
    hc_mix_mma64nqh: Function,
    mma_items: Function,
    p1_dense: bool,
    p1_moe: bool,
}

impl Gemv {
    const ROWS_PER_BLOCK: u32 = 8;

    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        let f = |n: &str| reg.function("gemv", n);
        Ok(Self {
            f: [
                f("astral_gemv_f32")?,
                f("astral_gemv_bf16")?,
                f("astral_gemv_q8_0")?,
                f("astral_gemv_nvfp4")?,
                f("astral_gemv_iq1_m")?,
                f("astral_gemv_iq2_xxs")?,
                f("astral_gemv_iq2_xs")?,
                f("astral_gemv_iq2_s")?,
                f("astral_gemv_iq3_xxs")?,
                f("astral_gemv_iq3_s")?,
                f("astral_gemv_iq4_xs")?,
                f("astral_gemv_q4_k")?,
            ],
            fq: [f("astral_gemv_q8_0_dp4a")?, f("astral_gemv_nvfp4_dp4a")?],
            fq_r1: f("astral_gemv_nvfp4_dp4a_r1")?,
            fq_s: [f("astral_gemv_nvfp4_s1")?, f("astral_gemv_nvfp4_s2")?, f("astral_gemv_nvfp4_s4")?],
            fq_mx: f("astral_gemv_mx4_s1")?,
            head_tc: f("astral_gemv_nvfp4_tc")?,
            head_scatter: f("astral_gemv_head_scatter")?,
            fq_mx_w: [f("astral_gemv_mx4_w2")?, f("astral_gemv_mx4_w4")?],
            quant: f("astral_quantize_x_q8")?,
            rb: [f("astral_gemv_f32_rowblock")?, f("astral_gemv_bf16_rowblock")?],
            multi: f("astral_gemv_q8_0_multi")?,
            multi_t: (1..=8).map(|t| f(&format!("astral_gemv_q8_0_multi_t{t}"))).collect::<Result<_>>()?,
            multi_mma: f("astral_gemv_q8_0_multi_mma")?,
            small_mma: astral_core::settings::var_os("ASTRAL_SMALL_DP4A").is_none(),
            items: [f("astral_gemm_q8_0_items")?, f("astral_gemm_nvfp4_items")?],
            items1: f("astral_gemm_nvfp4_items1")?,
            mma: [f("astral_gemm_q8_0_mma")?, f("astral_gemm_nvfp4_mma")?],
            mma2: [f("astral_gemm_q8_0_mma2")?, f("astral_gemm_nvfp4_mma2")?],
            mma3: [f("astral_gemm_q8_0_mma3")?, f("astral_gemm_nvfp4_mma3")?],
            iq_s8_fn: [f("astral_gemm_iq2_xxs_s8")?, f("astral_gemm_iq3_xxs_s8")?, f("astral_gemm_iq3_s_s8")?],
            iq_s8_policy: IqS8Policy::from_settings(),
            iq_s8_t128_fn: [f("astral_gemm_iq2_xxs_s8_t128")?, f("astral_gemm_iq3_xxs_s8_t128")?, f("astral_gemm_iq3_s_s8_t128")?],
            iq_s8_t128r_fn: [
                f("astral_gemm_iq2_xxs_s8_t128r")?,
                f("astral_gemm_iq3_xxs_s8_t128r")?,
                f("astral_gemm_iq3_s_s8_t128r")?,
                f("astral_gemm_iq2_xs_s8_t128r")?,
                f("astral_gemm_iq2_s_s8_t128r")?,
                f("astral_gemm_iq1_m_s8_t128r")?,
                f("astral_gemm_iq4_xs_s8_t128r")?,
                f("astral_gemm_q4_k_s8_t128r")?,
            ],
            iq_s8_t128w_fn: [
                f("astral_gemm_iq2_xxs_s8_t128w")?,
                f("astral_gemm_iq3_xxs_s8_t128w")?,
                f("astral_gemm_iq3_s_s8_t128w")?,
                f("astral_gemm_iq2_xs_s8_t128w")?,
                f("astral_gemm_iq2_s_s8_t128w")?,
                f("astral_gemm_iq1_m_s8_t128w")?,
                f("astral_gemm_iq4_xs_s8_t128w")?,
                f("astral_gemm_q4_k_s8_t128w")?,
            ],
            iq_s8_t128s_fn: [
                f("astral_gemm_iq2_xxs_s8_t128s")?,
                f("astral_gemm_iq3_xxs_s8_t128s")?,
                f("astral_gemm_iq3_s_s8_t128s")?,
                f("astral_gemm_iq2_xs_s8_t128s")?,
                f("astral_gemm_iq2_s_s8_t128s")?,
                f("astral_gemm_iq1_m_s8_t128s")?,
                f("astral_gemm_iq4_xs_s8_t128s")?,
                f("astral_gemm_q4_k_s8_t128s")?,
            ],
            iq_w8: matches!(astral_core::settings::var("ASTRAL_Q4_IQ_W8").as_deref(), Ok("1")),
            mma_iq: [
                f("astral_gemm_iq1_m_mma")?,
                f("astral_gemm_iq2_xxs_mma")?,
                f("astral_gemm_iq2_xs_mma")?,
                f("astral_gemm_iq2_s_mma")?,
                f("astral_gemm_iq3_xxs_mma")?,
                f("astral_gemm_iq3_s_mma")?,
                f("astral_gemm_iq4_xs_mma")?,
            ],
            mma4: f("astral_gemm_nvfp4_mma4")?,
            mma4_situ: f("astral_gemm_nvfp4_mma4_situ")?,
            mma5: f("astral_gemm_nvfp4_mma5")?,
            wgmma: f("astral_gemm_nvfp4_wgmma")?,
            wgmma2: {
                let fw = f("astral_gemm_nvfp4_wgmma2")?;
                // 3 stages of 21 KB (1024-aligned) of dynamic shared memory; fails harmlessly on
                // GPUs without that much (the kernel is only used on Hopper).
                let _ = fw.set_max_dynamic_shared(WGMMA2_SMEM);
                fw
            },
            zero: f("astral_zero_f32")?,
            sum_splits: f("astral_sum_splits_f32")?,
            q8_mma4: {
                // Two 48 KB blocks per SM need the whole 100 KB carveout (a hint; the driver may pick it anyway).
                let fq = f("astral_gemm_q8_0_mma4")?;
                let _ = fq.set_carveout(100);
                fq
            },
            mma4h: f("astral_gemm_nvfp4_mma4h")?,
            mma4h_situ: f("astral_gemm_nvfp4_mma4h_situ")?,
            mma4h32: f("astral_gemm_nvfp4_mma4h32")?,
            mma4h32_situ: f("astral_gemm_nvfp4_mma4h32_situ")?,
            q8_mma4h: {
                let fq = f("astral_gemm_q8_0_mma4h")?;
                let _ = fq.set_carveout(100);
                fq
            },
            // K22-N2b: ASTRAL_F16ACC=1 turns on both families, =fp4 only NVFP4 (mma4, mma4_situ), =q8 only Q8_0.
            f16acc: astral_core::settings::var_os("ASTRAL_F16ACC").is_some_and(|v| v == "1" || v == "fp4"),
            f16acc_q8: astral_core::settings::var_os("ASTRAL_F16ACC").is_some_and(|v| v == "1" || v == "q8"),
            // K22-N2c: =fp4h32, NVFP4 only, flushed to f32 every 32 k.
            f16acc_fp4_32: astral_core::settings::var_os("ASTRAL_F16ACC").is_some_and(|v| v == "fp4h32"),
            split_ws: None,
            launch_invariant: false,
            shared: [f("astral_gemv_bf16_x2")?, f("astral_gemv_bf16_x4")?, f("astral_gemv_bf16_x8")?],
            shared_q8: [f("astral_gemv_q8_0_x2")?, f("astral_gemv_q8_0_x4")?, f("astral_gemv_q8_0_x8")?],
            shared_q8_r: [
                [f("astral_gemv_q8_0_x2r2")?, f("astral_gemv_q8_0_x4r2")?, f("astral_gemv_q8_0_x8r2")?],
                [f("astral_gemv_q8_0_x2r4")?, f("astral_gemv_q8_0_x4r4")?, f("astral_gemv_q8_0_x8r4")?],
            ],
            f_q6: f("astral_gemv_q6")?,
            shared_q6: [f("astral_gemv_q6_x2")?, f("astral_gemv_q6_x4")?, f("astral_gemv_q6_x8")?],
            shared_q6_r: [[f("astral_gemv_q6_x2r2")?, f("astral_gemv_q6_x4r2")?, f("astral_gemv_q6_x8r2")?], [f("astral_gemv_q6_x2r4")?, f("astral_gemv_q6_x4r4")?, f("astral_gemv_q6_x8r4")?]],
            q6_to_q8: f("astral_q6_to_q8")?,
            q6_ws: std::sync::Mutex::new(Vec::new()),
            q6_cap: std::sync::atomic::AtomicUsize::new(0),
            q8_rows: match astral_core::settings::var("ASTRAL_Q8_WARP_ROWS").as_deref() {
                Ok("2") => 2,
                Ok("4") => 4,
                _ => 1,
            },
            q8_rows_min_n: astral_core::settings::var("ASTRAL_Q8_WARP_ROWS_MIN_N").ok().and_then(|v| v.parse().ok()).unwrap_or(4096),
            shared_rows: 1,
            shared_min_n: 0,
            grouped: f("astral_gemv_nvfp4_grouped")?,
            moe_group: true,
            sort_slots: f("astral_moe_sort_slots")?,
            sorted: f("astral_gemv_nvfp4_sorted")?,
            grouped_iq: [
                f("astral_gemv_iq1_m_grouped")?,
                f("astral_gemv_iq2_xxs_grouped")?,
                f("astral_gemv_iq2_xs_grouped")?,
                f("astral_gemv_iq2_s_grouped")?,
                f("astral_gemv_iq3_xxs_grouped")?,
                f("astral_gemv_iq3_s_grouped")?,
                f("astral_gemv_iq4_xs_grouped")?,
                f("astral_gemv_q4_k_grouped")?,
            ],
            grouped_iq_mrx: {
                let v = |t: &str| -> Result<[Function; 3]> { Ok([f(&format!("astral_gemv_{t}_mrx0"))?, f(&format!("astral_gemv_{t}_mrx1"))?, f(&format!("astral_gemv_{t}_mrx2"))?]) };
                [v("iq1_m")?, v("iq2_xxs")?, v("iq2_xs")?, v("iq2_s")?, v("iq3_xxs")?, v("iq3_s")?, v("iq4_xs")?, v("q4_k")?]
            },
            iq_mrx: matches!(astral_core::settings::var("ASTRAL_Q4_IQ_MRX").as_deref(), Ok("1")),
            dq_iq: [f("astral_gemv_iq3_xxs_dq")?, f("astral_gemv_iq3_s_dq")?, f("astral_gemv_iq4_xs_dq")?, f("astral_gemv_q4_k_dq")?],
            iq_dq: matches!(astral_core::settings::var("ASTRAL_Q4_IQ_DQ").as_deref(), Ok("1")),
            dq3_iq3s: [f("astral_gemv_iq3_s_dq3a")?, f("astral_gemv_iq3_s_dq3b")?, f("astral_gemv_iq3_s_dq3c")?],
            iq_dq3: matches!(astral_core::settings::var("ASTRAL_Q4_IQ_DQ3").as_deref(), Ok("1")),
            sorted_iq: [
                f("astral_gemv_iq1_m_sorted")?,
                f("astral_gemv_iq2_xxs_sorted")?,
                f("astral_gemv_iq2_xs_sorted")?,
                f("astral_gemv_iq2_s_sorted")?,
                f("astral_gemv_iq3_xxs_sorted")?,
                f("astral_gemv_iq3_s_sorted")?,
                f("astral_gemv_iq4_xs_sorted")?,
                f("astral_gemv_q4_k_sorted")?,
            ],
            moe_sort: true,
            iq_mma: !matches!(astral_core::settings::var("ASTRAL_Q4_IQ_MMA").as_deref(), Ok("0")),
            tf32: f("astral_gemm_bf16_tf32")?,
            tf32_s: f("astral_gemm_bf16_tf32_s")?,
            tf32q: f("astral_gemm_q8_0_tf32")?,
            tf32q_s: f("astral_gemm_q8_0_tf32_s")?,
            f16q: f("astral_gemm_q8_0_f16")?,
            f16q_s: f("astral_gemm_q8_0_f16_s")?,
            f16q6: [f("astral_gemm_q6_f16")?, f("astral_gemm_q6_f16_s")?],
            q6_mma: f("astral_gemv_q6_mma")?,
            bf16_mma: f("astral_gemv_bf16_mma")?,
            q6_mma_p: {
                let x = f("astral_gemv_q6_mma_p")?;
                x.set_max_dynamic_shared(Q6P_MAX_SMEM)?;
                x
            },
            q6_mma_pipe: matches!(astral_core::settings::var("ASTRAL_Q4_Q6MMA_PIPE").as_deref(), Ok("1")),
            q8_f16: false,
            f16q_l: f("astral_gemm_q8_0_f16_l")?,
            hc_mix_mma: f("astral_q4_hc_mix_mma")?,
            hc_mix_mma2: f("astral_q4_hc_mix_mma2")?,
            hc_mix_mma_n: [f("astral_q4_hc_mix_mma_n")?, f("astral_q4_hc_mix_mma2n")?],
            bf16_mn_fn: f("astral_gemm_bf16_f16_mn")?,
            bf16_mw_fn: {
                let a = [f("astral_gemm_bf16_f16_mw")?, f("astral_gemm_bf16_f16_mw3")?, f("astral_gemm_bf16_f16_mwr")?, f("astral_gemm_bf16_f16_mw16")?];
                a[0].set_max_dynamic_shared(BF16_MW_SMEM)?;
                a[1].set_max_dynamic_shared(BF16_MW3_SMEM)?;
                a[2].set_max_dynamic_shared(BF16_MW_SMEM)?;
                a[3].set_max_dynamic_shared(BF16_MW_SMEM)?;
                a
            },
            bf16_mw: match astral_core::settings::var("ASTRAL_Q4_BF16_MW").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                Ok("3") => 3,
                Ok("4") => 4,
                _ => 0,
            },
            hc_mix2: matches!(astral_core::settings::var("ASTRAL_Q4_HC_MIX2").as_deref(), Ok("1")),
            hc_mix64: matches!(astral_core::settings::var("ASTRAL_Q4_HC_MIX64").as_deref(), Ok("1")),
            hc_mix_mma64q: [f("astral_q4_hc_mix_mma64q")?, f("astral_q4_hc_mix_mma64nq")?],
            bf16_mnh_fn: f("astral_gemm_bf16_f16_mnh")?,
            bf16_mwh_fn: {
                let a = [f("astral_gemm_bf16_f16_mwh")?, f("astral_gemm_bf16_f16_mwrh")?];
                for g in &a {
                    g.set_max_dynamic_shared(BF16_MW_SMEM)?;
                }
                a
            },
            hc_mix_mma_nh: [f("astral_q4_hc_mix_mma_nh")?, f("astral_q4_hc_mix_mma2nh")?],
            hc_mix_mma_nqh: [f("astral_q4_hc_mix_mma_nqh")?, f("astral_q4_hc_mix_mma2nqh")?],
            hc_mix_mma64nqh: f("astral_q4_hc_mix_mma64nqh")?,
            q8_l: false,
            bf16_l_fn: f("astral_gemm_bf16_f16_l")?,
            bf16_l: false,
            bf16_m_fn: f("astral_gemm_bf16_f16_m")?,
            bf16_m: matches!(astral_core::settings::var("ASTRAL_Q4_BF16_M").as_deref(), Ok("1")),
            s8_l_fn: f("astral_gemm_q8_0_s8_l")?,
            s8_lc_fn: f("astral_gemm_q8_0_s8_lc")?,
            // Two 47 KB blocks per SM need the largest shared-memory carveout.
            s8_lw_q6: f("astral_gemm_q6_s8_lw")?,
            s8_lw_fn: {
                let a = [f("astral_gemm_q8_0_s8_lw")?, f("astral_gemm_q8_0_s8_lw2")?, f("astral_gemm_q8_0_s8_lw4")?];
                a.iter().try_for_each(|x| x.set_carveout(100))?;
                a[2].set_max_dynamic_shared(S8W4_SMEM)?;
                a
            },
            s8_lwn_fn: {
                let x = f("astral_gemm_q8_0_s8_lwn")?;
                x.set_carveout(100)?;
                x.set_max_dynamic_shared(S8LWN_SMEM)?;
                x
            },
            s8_lw: match astral_core::settings::var("ASTRAL_Q4_S8_LW").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                Ok("4") => 4,
                Ok("5") => 5,
                Ok("6") => 6,
                _ => 0,
            },
            s8_sc: matches!(astral_core::settings::var("ASTRAL_Q4_S8_SC").as_deref(), Ok("1")),
            dense_s8: false,
            s8_ws: std::sync::Mutex::new(None),
            s8_fills: std::sync::atomic::AtomicU64::new(0),
            hc_mix_mma_q: [f("astral_q4_hc_mix_mma_q")?, f("astral_q4_hc_mix_mma2q")?, f("astral_q4_hc_mix_mma_nq")?, f("astral_q4_hc_mix_mma2nq")?],
            mma_items: f("astral_moe_mma_items")?,
            p1_dense: false,
            p1_moe: false,
        })
        .and_then(|mut g| {
            // PW-04 (default off): ASTRAL_SHARED_ROWS=B or B:min_n, see Gemv::set_shared_rows.
            if let Some(v) = astral_core::settings::var_os("ASTRAL_SHARED_ROWS") {
                let v = v.to_string_lossy().into_owned();
                let (b, n) = v.split_once(':').unwrap_or((v.as_str(), "0"));
                match (b.parse::<u32>(), n.parse::<u32>()) {
                    (Ok(b), Ok(n)) => g.set_shared_rows(b, n)?,
                    _ => return Err(invalid(format!("ASTRAL_SHARED_ROWS={v}: want B or B:min_n"))),
                }
            }
            // M4-C (default tf32; f16 is lossy): ASTRAL_Q4_DENSE_MMA=f16 runs the Q8_0 matrices of launch_tf32 on f16 mma.
            match astral_core::settings::var_os("ASTRAL_Q4_DENSE_MMA") {
                None => {}
                Some(v) if v == "tf32" => g.q8_f16 = false,
                Some(v) if v == "f16" => g.q8_f16 = true,
                Some(v) => return Err(invalid(format!("ASTRAL_Q4_DENSE_MMA={}: want tf32 or f16", v.to_string_lossy()))),
            }
            // Q4-21 (default off): ASTRAL_Q4_GEMM_L=1 runs f16 Q8_0 launches of at least 256 rows in 128 x 128 tiles (the same bits).
            match astral_core::settings::var_os("ASTRAL_Q4_GEMM_L") {
                None => {}
                Some(v) if v == "1" => g.q8_l = true,
                Some(v) if v == "0" => g.q8_l = false,
                Some(v) => return Err(invalid(format!("ASTRAL_Q4_GEMM_L={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-21 (default off, P1): ASTRAL_Q4_BF16_L=1 runs BF16 launch_tf32 launches of more than 16 rows on f16 mma.
            match astral_core::settings::var_os("ASTRAL_Q4_BF16_L") {
                None => {}
                Some(v) if v == "1" => g.bf16_l = true,
                Some(v) if v == "0" => g.bf16_l = false,
                Some(v) => return Err(invalid(format!("ASTRAL_Q4_BF16_L={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-21 (default off, P1): ASTRAL_Q4_DENSE_S8=1 runs large Q8_0 launch_tf32 launches on int8 mma (P0's bits).
            match astral_core::settings::var_os("ASTRAL_Q4_DENSE_S8") {
                None => {}
                Some(v) if v == "1" => g.dense_s8 = true,
                Some(v) if v == "0" => g.dense_s8 = false,
                Some(v) => return Err(invalid(format!("ASTRAL_Q4_DENSE_S8={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-14b (default on): ASTRAL_MOE_GROUP=0 turns off the grouped routed NVFP4 kernel.
            match astral_core::settings::var_os("ASTRAL_MOE_GROUP") {
                None => {}
                Some(v) if v == "1" => g.moe_group = true,
                Some(v) if v == "0" => g.moe_group = false,
                Some(v) => return Err(invalid(format!("ASTRAL_MOE_GROUP={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-14c (default on): ASTRAL_MOE_SORT=0 turns off the sorted routed NVFP4 kernel for long launches.
            match astral_core::settings::var_os("ASTRAL_MOE_SORT") {
                None => {}
                Some(v) if v == "1" => g.moe_sort = true,
                Some(v) if v == "0" => g.moe_sort = false,
                Some(v) => return Err(invalid(format!("ASTRAL_MOE_SORT={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-14d (default off): ASTRAL_P1_PREFILL=dense|moe|all turns on the P1 prefill paths, 0 keeps them off.
            match astral_core::settings::var_os("ASTRAL_P1_PREFILL") {
                None => {}
                Some(v) if v == "0" => g.set_p1_prefill(false, false),
                Some(v) if v == "dense" => g.set_p1_prefill(true, false),
                Some(v) if v == "moe" => g.set_p1_prefill(false, true),
                Some(v) if v == "all" => g.set_p1_prefill(true, true),
                Some(v) => return Err(invalid(format!("ASTRAL_P1_PREFILL={}: want 0, dense, moe or all", v.to_string_lossy()))),
            }
            Ok(g)
        })
    }

    /// PW-04: with `rows` 2, 4 or 8, a BF16 launch whose slots all read one matrix (`n_mats == 1`, more than one
    /// slot, `n >= min_n`, on the warp-per-row path) takes the shared-matrix kernel: each weight row is read once
    /// for up to `rows` slots. Every slot's output bits are those of the warp-per-row kernel, so only the time
    /// changes. 1 turns it off (the default).
    pub fn set_shared_rows(&mut self, rows: u32, min_n: u32) -> Result<()> {
        if ![1, 2, 4, 8].contains(&rows) {
            return Err(invalid(format!("shared rows {rows}: want 1, 2, 4 or 8")));
        }
        (self.shared_rows, self.shared_min_n) = (rows, min_n);
        Ok(())
    }

    /// The [`Gemv::set_shared_rows`] setting, `(rows, min_n)`.
    pub fn shared_rows(&self) -> (u32, u32) {
        (self.shared_rows, self.shared_min_n)
    }

    /// Q4-14b: with `on` (the default; `ASTRAL_MOE_GROUP=0` turns it off) [`Gemv::launch_ids_grouped`] shares each
    /// expert's weight loads between the slots that chose it. Only the time changes.
    pub fn set_moe_group(&mut self, on: bool) {
        self.moe_group = on;
    }

    /// L1 (v3.0.421): with `on` [`Gemv::launch_ids`] (1 to 64 slots) and [`Gemv::launch_ids_grouped`] run the IQ types on
    /// `astral_gemv_<iq>_mrx*` (`ASTRAL_Q4_IQ_MRX=1`): the same bits, 2 rows a warp up to 16 slots and 4 above.
    pub fn set_iq_mrx(&mut self, on: bool) {
        self.iq_mrx = on;
    }

    /// L1 (v3.0.425, B class): with `on` [`Gemv::iq_dq`] admits IQ3_XXS / IQ3_S / IQ4_XS / Q4_K matrices (`ASTRAL_Q4_IQ_DQ=1`).
    pub fn set_iq_dq(&mut self, on: bool) {
        self.iq_dq = on;
    }

    /// L4 (v3.0.436, A class): with `on` [`Gemv::launch_ids_dq`] takes `astral_gemv_iq3_s_dq3{a,b,c}` for IQ3_S where the shape
    /// allows (`ASTRAL_Q4_IQ_DQ3=1`); the outputs keep the bits of `astral_gemv_iq3_s_dq`.
    pub fn set_iq_dq3(&mut self, on: bool) {
        self.iq_dq3 = on;
    }

    /// Whether [`Gemv::launch_ids_dq`] takes `m` (an IQ3_XXS / IQ3_S / IQ4_XS / Q4_K matrix) under [`Gemv::set_iq_dq`].
    pub fn iq_dq(&self, m: &GemvMatrix) -> bool {
        self.iq_dq && matches!(m.ty, GemvType::Iq3Xxs | GemvType::Iq3S | GemvType::Iq4Xs | GemvType::Q4K)
    }

    /// The [`Gemv::set_moe_group`] setting.
    pub fn moe_group(&self) -> bool {
        self.moe_group
    }

    /// Q4-14c: whether the caller routes long launches through [`Gemv::sort_slots`] and [`Gemv::launch_sorted`]
    /// (default on; `ASTRAL_MOE_SORT=0` turns it off). Only the time changes.
    pub fn moe_sort(&self) -> bool {
        self.moe_sort
    }
}
