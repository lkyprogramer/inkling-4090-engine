// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Qwen4-35B-A3B on the GPU (Q4-08), numerics profile P0 / `Q4-W4A16-REF`, eager launches.
//!
//! Weights come from the ModelOpt NVFP4 release: the routed experts stay NVFP4 (one copy, no
//! prefill fragment planes, `weight_scale_2` as the per-expert matrix scale; gate and up share it,
//! checked on load), every other matrix stays BF16; the embedding table and the FP8 PLE table stay
//! in host memory and are read by rows. Every GEMV takes f32 activations and accumulates in f32,
//! and the QSA K/V cache holds f16 (the indexer's raw and block keys stay f32, the latter f16 with `ASTRAL_Q4_IDX_K16=1`; the raw keys live in
//! a ring of one launch plus c - 1 rows and the block scores are computed in query groups under
//! [`INDEXER_SCORE_BYTES`], so neither grows with capacity x launch size), so this session
//! differs from the CPU reference ([`super::ref_weights`]) by f32 rounding and the f16 K/V;
//! faster profiles (int8 / f16 activations, tensor-core prefill, graphs) are later work with their
//! own gates. On sm_86 / sm_89 the GDN delta rule runs its recurrent kernel at every token count
//! (the chunked kernels need more shared memory than one block gets there). The GEMVs are
//! launch-invariant ([`Gemv::set_launch_invariant`]), so a token's arithmetic does not depend on the
//! launch size: one-token steps and launches of any length give the same bits (Q4-10a).
//!
//! Execution follows an [`ExecutionPlan`] (Q4-F01): each visit runs its weight layer on the state it
//! owns (a GDN or QSA state slot, and a PLE conv history on a PLE visit). The plan is checked
//! ([`ExecutionPlan::check`]) before any state is allocated; the trunk plan has one visit per
//! layer, in order, so it runs the same kernels on the same data as the layer loop it replaced.
//! Dump and teacher indices are visit indices (the layer index for the trunk).
//!
//! One request at a time: [`Session::prefill`] / [`Session::step`] advance `pos`; [`Session::reset`]
//! clears every state (GDN conv and recurrence, QSA K/V and indexer keys, PLE conv rows and token
//! history).
//!
//! Speculative steps (Q4-12) go through the session's [`StateTxn`], the single anchor / consumed
//! boundary: [`Session::verify`] runs the anchor and its drafts in one launch after copying the state
//! that launch overwrites in place (every GDN slot's conv tail and recurrence, every PLE conv
//! history, the PLE token history); [`Session::commit`] keeps the anchor and the accepted drafts by
//! restoring that copy and redoing the kept tokens' state updates from the verify's record (LQ-PW05, the default;
//! [`CommitMode::Replay`] replays them through the whole network) — nothing to do when every draft is accepted;
//! [`Session::rollback`] restores the copy. Position-indexed state needs no copy: a QSA K/V row, a
//! raw indexer key or a block key past the boundary is never read by a query at or before it, and
//! the launch that later reaches those positions rewrites them before any of its queries reads
//! them (the raw-key ring keeps a launch plus c - 1 rows, so a step's rows alias only positions at
//! least c before its start, which no later block reads). With the launch-invariant GEMVs the
//! replay gives the bits sequential decoding gives. A launch that fails part-way poisons the
//! session until [`Session::reset`]. [`Session::trace`] runs a prompt with every layer's output copied out, optionally
//! replacing each layer's input with a teacher's (layer-isolated comparison with the reference).
//!
//! A DFlash2 draft (Q4-13, [`Session::attach_draft`]) takes the attention inputs named by
//! [`TapStyle::NextAttnInput`] for committed tokens. Prefill can restrict the feed to the tails
//! before stops and omit unused tap copies. [`Session::propose`] runs the draft at the committed boundary.
//!
//! The native MTP draft (Q4-13M, [`Session::attach_mtp`]) works the same way: every launch keeps its final
//! streams (before the final mixer), every committed token enters the MTP block as the pair (the trunk's streams
//! of the position before it, its embedding), one position behind the trunk, and [`Session::propose_mtp`] runs
//! the block from the committed boundary, the first step on the trunk's streams, each later one on the block's own
//! output. Its K/V rows past the boundary are position-indexed like the trunk's QSA rows: the next commit rewrites
//! them from the boundary before any of its rows reads them.
//!
//! LQ-R02 negative controls: [`LoopWeights::upload_with`] builds one deliberate loop defect
//! ([`LoopFault`]) into a looped session, and [`TxnFault::SkipExtraPassRestore`] leaves the extra
//! passes' GDN slots out of a restore; the default of each runs the checked code unchanged.

mod prefix;
mod run;
pub use prefix::{Chain, Held, PrefixCache, END_MARKS};

pub use run::{RunId, Runs};

use super::config::{GateKind, LayerKind, QsaSpec, Qwen4Spec};
use super::draft::{Ask, Draw, GpuDraft, Guess, ProposalDetail};
use super::hostpark::{Extent, HostStore};
use super::loop_ref::{LoopRef, SHatMode};
use super::memory::{self, indexer_ring_rows, indexer_score_rows, INDEXER_SCORE_BYTES};
use super::mtp_ref::HNorm;
use super::plan::{ExecutionPlan, TapPoint, TapStyle, Visit};
use super::ple_hash::PleHash;
use super::ref_weights::{fused_expert_f32, mtp_expert_nvfp4};
use super::weights::PREFIX;
use astral_core::{AstralError, Result};
use astral_gpu::{BlockPool, Context, Dev, DeviceBuffer, DeviceCopy, Event, PagedRange, PinnedBuffer, Stream};
use astral_kernels::ops::{Gemv, GemvMatrix, GemvType, QAct};
use astral_kernels::qwen::{GdnShape, QwenOps};
use astral_kernels::qwen4::{idx_key_len, sparse_max_splits, sparse_workspace, AheadSpan, AheadSpans, NormGate, Qwen4Ops, AHEAD_SPANS};
use astral_kernels::qwen4_rows::{rows_table, AttnShape, DraftRow, GdnPrep, GdnRows, IdxShape, Kv8, Qwen4Rows, Seg, StateOff, IDX_SOLO, ROWS_MAX, SEGS_MAX, TABLE_WORDS};
use astral_kernels::KernelRegistry;
use astral_kvcache::{Commit, StateTxn, TxnError};
use astral_loader::safetensors_set::{SafetensorsSet, TensorLoc};
use astral_loader::Gguf;
use astral_quant::{modelopt_nvfp4_to_planes, modelopt_nvfp4_to_planes_into};
use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

mod cands;
mod drafts;
mod launch;
mod lazy;
mod looped;
mod planes;
mod prefill;
mod state;
mod weights;
pub use cands::*;
use launch::*;
pub use lazy::*;
pub use looped::*;
pub use planes::inspect_iq_planes;
pub use prefill::*;
pub use state::*;
pub use weights::*;

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("qwen4 session: {m}"))
}

enum MixState {
    Gdn { conv: DeviceBuffer<f32>, ssm: DeviceBuffer<f32> },
    Qsa { kv: QsaKv, raw: DeviceBuffer<f32>, bkeys: DeviceBuffer<f32> },
}

/// One QSA layer's K / V rows (`[capacity][kv heads][256]`): f16, or Q4-17b's FP8 E4M3 with one f32 scale per
/// (position, kv head) of K and of V (`ASTRAL_Q4_KV=fp8`; `Qwen4Ops::attn_prep8` / `attn_sparse8`).
enum QsaKv {
    F16 { kc: DeviceBuffer<u16>, vc: DeviceBuffer<u16> },
    Fp8 { kc: DeviceBuffer<u8>, vc: DeviceBuffer<u8>, ks: DeviceBuffer<f32>, vs: DeviceBuffer<f32> },
}

impl QsaKv {
    fn new(ctx: &Arc<Context>, rows: usize, kvh: usize, hd: usize, fp8: bool) -> Result<Self> {
        let n = rows * kvh * hd;
        Ok(if fp8 {
            Self::Fp8 { kc: DeviceBuffer::zeroed(ctx, n)?, vc: DeviceBuffer::zeroed(ctx, n)?, ks: DeviceBuffer::zeroed(ctx, rows * kvh)?, vs: DeviceBuffer::zeroed(ctx, rows * kvh)? }
        } else {
            Self::F16 { kc: DeviceBuffer::zeroed(ctx, n)?, vc: DeviceBuffer::zeroed(ctx, n)? }
        })
    }

    /// Q4-23: rows [src_row, src_row + rows) of `src` into rows [dst_row, ...) (both of the same kind), on `st`.
    #[allow(clippy::too_many_arguments)]
    fn copy_rows(&mut self, src: &QsaKv, dst_row: usize, src_row: usize, rows: usize, kvh: usize, hd: usize, st: &Stream) -> Result<()> {
        let (e, s) = (kvh * hd, kvh);
        match (self, src) {
            (Self::F16 { kc, vc }, QsaKv::F16 { kc: k2, vc: v2 }) => {
                kc.copy_range_from_async(dst_row * e, k2, src_row * e, rows * e, st)?;
                vc.copy_range_from_async(dst_row * e, v2, src_row * e, rows * e, st)
            }
            (Self::Fp8 { kc, vc, ks, vs }, QsaKv::Fp8 { kc: k2, vc: v2, ks: s2, vs: w2 }) => {
                kc.copy_range_from_async(dst_row * e, k2, src_row * e, rows * e, st)?;
                vc.copy_range_from_async(dst_row * e, v2, src_row * e, rows * e, st)?;
                ks.copy_range_from_async(dst_row * s, s2, src_row * s, rows * s, st)?;
                vs.copy_range_from_async(dst_row * s, w2, src_row * s, rows * s, st)
            }
            _ => Err(bad("QSA K / V copy between f16 and FP8 states".into())),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::F16 { kc, vc } => kc.bytes() + vc.bytes(),
            Self::Fp8 { kc, vc, ks, vs } => kc.bytes() + vc.bytes() + ks.bytes() + vs.bytes(),
        }
    }

    /// KV-1: the FP8 scales to zero (the K / V rows themselves are blocks of a pool, zeroed when mapped).
    fn zero_scales_async(&mut self, st: &Stream) -> Result<()> {
        match self {
            Self::F16 { .. } => Ok(()),
            Self::Fp8 { ks, vs, .. } => {
                ks.zero_async(st)?;
                vs.zero_async(st)
            }
        }
    }

    fn zero_async(&mut self, st: &Stream) -> Result<()> {
        match self {
            Self::F16 { kc, vc } => {
                kc.zero_async(st)?;
                vc.zero_async(st)
            }
            Self::Fp8 { kc, vc, ks, vs } => {
                kc.zero_async(st)?;
                vc.zero_async(st)?;
                ks.zero_async(st)?;
                vs.zero_async(st)
            }
        }
    }
}

/// Routed activations and work lists. The IQ S8 consumers can operate on q/d alone.
struct P1Moe {
    qx: QAct,
    qa: QAct,
    items: DeviceBuffer<u32>,
    items128: DeviceBuffer<u32>,
    idx: DeviceBuffer<u32>,
    /// Q4-21 (`ASTRAL_Q4_MOE_NOREP=1`): each sorted slot's token (`idx / top_k`), so gate / up read `qx` quantised from the
    /// tokens' own rows (the same bits as from their copies).
    xtok: DeviceBuffer<u32>,
    norep: bool,
    /// Q4-21 (`ASTRAL_Q4_SWQ8=1`): SwiGLU writes `qa` directly (`astral_qw_swiglu_q8`: the same bits as SwiGLU, then quantize).
    swq8: bool,
}

/// M4-A2: rows per launch of the sparse attention reader. Its split workspace (heads x splits x 258 floats per row,
/// about 545 KB at Qwen4's shape) is sized for this many rows instead of `tmax`.
const SPARSE_ROWS: usize = 128;

/// M4-E: PLE rows per reader thread before a launch's rows are split (a decode or verify launch reads on the caller's).
const PLE_ROWS_PER_READER: usize = 512;

/// Embedding rows per reader thread before a launch's rows are split across worker threads.
const EMB_ROWS_PER_READER: usize = 256;

/// M4-A2: the launch's first position and those of its later `SPARSE_ROWS` blocks, `pos + j SPARSE_ROWS`.
fn row_positions(pos: u32, t: usize) -> Vec<i32> {
    (0..t.div_ceil(SPARSE_ROWS)).map(|j| (pos as usize + j * SPARSE_ROWS) as i32).collect()
}

/// Q4-21 (`ASTRAL_Q4_MIX_Q`): the int8 activations the fused mix writes: the dense int8 GEMM's workspace (the mixer's input
/// projection) or the P1 MoE's `qx` (MOE_NOREP: one row per token).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MixQ {
    Ws,
    Qx,
}

/// Device scratch for up to `tmax` tokens per launch.
struct Scratch {
    tmax: usize,
    lmax: usize,
    /// Q4-21 (`ASTRAL_Q4_SCRATCH_ALIAS=1`): the GDN, QSA and routed-MoE groups share memory, so nothing may read one after
    /// its phase of a layer (traces of the kept blocks are refused).
    alias: bool,
    /// Q4-21 (P1, opt-in, launches of more than 16 tokens: never a verify): `ASTRAL_Q4_HC_MMA=1` runs the gated-residual mix through a TF32 GEMM
    /// into `hcd` (`[tmax][S H]`) from `hca` (`[tmax][lowrank]`), empty when off; `ASTRAL_Q4_P1_ROUTER=1` the router through
    /// [`mm`].
    hca: DeviceBuffer<f32>,
    hcd: DeviceBuffer<f32>,
    hc_mma: bool,
    /// Q4-21 (`ASTRAL_Q4_HC_FUSE=1`, with `hc_mma`): the mix's GEMM and combine in one kernel ([`astral_kernels::ops::Gemv::hc_mix_mma`]).
    hc_fuse: bool,
    /// Q4-21 (`ASTRAL_Q4_HC_IRMS=1`): an inject also normalises the streams for the next step (a layer's MLP step, or the next
    /// visit's attention step) ([`astral_kernels::qwen4::Qwen4Ops::hc_inject_rms`]); `n_ready` says `n` holds them.
    hc_irms: bool,
    n_ready: bool,
    /// Q4-21 (`ASTRAL_Q4_HC_LAZY=1`, with `hc_irms` and `hc_fuse`): an inject stores each row's `1 / rms` in `hinv` instead of the
    /// normalised streams, and the next step's dz GEMM and mix normalise `x` as they read it (the same bits); `n_lazy` (with
    /// `n_ready`) says `hinv` holds them and `n` holds nothing.
    hc_lazy: bool,
    n_lazy: bool,
    /// L4 (`ASTRAL_Q4_REC_DIRECT=1`): in a state-only verify the GDN input projections and the PLE gate write their rows straight into
    /// the record, and the step reads them there, instead of writing scratch and copying (61 device copies per verify on trunk).
    rec_direct: bool,
    /// Q4-21 (`ASTRAL_Q4_PREQ=1`): the GDN output norm and the QSA output gate quantise straight into the int8 activations of the
    /// output projection ([`astral_kernels::ops::Gemv::launch_s8_with`]) where it takes the int8 GEMM: the same bits, one launch
    /// and one f32 round trip fewer.
    preq: bool,
    /// Q4-21 (`ASTRAL_Q4_IQ_SWQ=1`, with SWQ8, IQ_RAW and IQ_W8): the IQ gate_up kernel applies SwiGLU and quantises in its epilogue.
    iq_swq: bool,
    /// Q4-21 (`ASTRAL_Q4_COMB_INJ=1`, with HC_LAZY): the MoE leaves its combine to hc_step's lazy inject (one kernel).
    comb_inj: bool,
    /// `ASTRAL_Q4_COMB_RMS=1` (with HC_IRMS): the same at most 8 tokens, into the inject that normalises for the next step.
    comb_rms: bool,
    /// Q4-21 (`ASTRAL_Q4_QX_SHARE=1`): the shared expert's gate_up int8 GEMM reads the routed experts' activations (`quantize(inp)`
    /// under MOE_NOREP) instead of quantising `inp` again.
    qx_share: bool,
    /// The deferred combine (top-k, offset of the shared gate in `sgu`, its stride): set by the MoE, taken by hc_step.
    comb_defer: Option<(u32, usize, usize)>,
    /// Q4-21 (`ASTRAL_Q4_MIX_Q=1`): the fused mix also quantises `inp` per 32 for the step's first int8 GEMM.
    mix_q: bool,
    /// Where the next hc_step's mix quantises (set by layer_forward before the step, taken by hc_step).
    mixq_want: Option<MixQ>,
    /// What the last mix left: the int8 workspace fill (`Gemv::s8_fill`), or true in `mixq_qx` for the MoE's `qx`.
    mixq_fill: Option<u64>,
    mixq_qx: bool,
    hinv: DeviceBuffer<f32>,
    p1_router: bool,
    emb: DeviceBuffer<u16>,
    x: DeviceBuffer<f32>,
    /// L4 (`ASTRAL_Q4_PF_F16S=1`, B class): f16 residual streams for prefill launches on the lazy HC path; `xbf` says the current launch keeps its
    /// streams here instead of in `x` (set by launch_kernels).
    xb: Option<DeviceBuffer<u16>>,
    xbf: bool,
    n: DeviceBuffer<f32>,
    dz: DeviceBuffer<f32>,
    inp: DeviceBuffer<f32>,
    inj: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    qkvz: DeviceBuffer<f32>,
    ab: DeviceBuffer<f32>,
    qkvc: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>,
    core: DeviceBuffer<f32>,
    gn: DeviceBuffer<f32>,
    qkvi: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    attn: DeviceBuffer<f32>,
    qi: DeviceBuffer<f32>,
    scores: DeviceBuffer<f32>,
    kept: DeviceBuffer<i32>,
    nkept: DeviceBuffer<i32>,
    work: DeviceBuffer<f32>,
    ple_rows: DeviceBuffer<u8>,
    em: DeviceBuffer<f32>,
    value: DeviceBuffer<f32>,
    line: DeviceBuffer<f32>,
    rl: DeviceBuffer<f32>,
    ids: DeviceBuffer<i32>,
    /// Q4-14c: the routed slots sorted by expert (`Gemv::sort_slots`) and each expert's start, `[experts + 1]`.
    sort_order: DeviceBuffer<i32>,
    sort_start: DeviceBuffer<i32>,
    /// Q4-14d: the P1 routed-expert buffers, only with `ASTRAL_P1_PREFILL=moe|all`.
    p1: Option<P1Moe>,
    rw: DeviceBuffer<f32>,
    xr: DeviceBuffer<f32>,
    gu: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    sgu: DeviceBuffer<f32>,
    sact: DeviceBuffer<f32>,
    sy: DeviceBuffer<f32>,
    zero_ids: DeviceBuffer<i32>,
    pos: DeviceBuffer<i32>,
    logits: DeviceBuffer<f32>,
    /// Q4-14: the greedy choices of the logits rows.
    choice: DeviceBuffer<i32>,
    /// Q4-21 (`ASTRAL_Q4_ARGMAX_MB`): the per-block partials of the greedy choice (up to ARGMAX_MB_ROWS rows).
    choice_part: DeviceBuffer<u32>,
    /// Q4-21 (`ASTRAL_Q4_GPU_SAMPLE`): the sampling candidates of the logits rows ([`Session::cand_rows`]) and their per-row
    /// spans, allocated at first use.
    cand: Option<Cand>,
    /// S4-a (`ASTRAL_Q4_SAMPLE_SEL`, default on; `=0` disables): [`Session::cand_rows`] through `Qwen4Ops::sample_sel` (one host round
    /// trip), and its scratch, output and row count, allocated at first use.
    sample_sel: bool,
    cand_sel: Option<CandSel>,
    /// `ASTRAL_Q4_CAND_AHEAD=1` (default off; needs `sample_sel`): a lazy verify launches the selection of its candidates behind
    /// itself, so the device goes on without the host; `cand_ask`: the span and top_k asked for ([`Session::expect_cands`]).
    cand_ahead: bool,
    cand_ask: Option<(f32, usize)>,
    /// L0 (`ASTRAL_Q4_ROUTE_LOG=1`, diagnostics, default off): `[ROUTE_LOG_VISITS][lmax][top_k]`, each visit's routed ids of
    /// the last launch of at most lmax rows, copied after the router ([`Session::route_distinct`]).
    route_log: Option<DeviceBuffer<i32>>,
    /// The visit layer_forward runs (set by the visit loop; ROUTE_LOG_VISITS outside it): its slot of `route_log`.
    route_visit: usize,
    /// Diagnostics ([`Session::force_routes`]): routed ids, laid out as `route_log`, that replace the router's.
    route_force: Option<DeviceBuffer<i32>>,
    /// L1 (`ASTRAL_Q4_PAR=1`): the second lane of [`layer_forward`] for launches of at most 8 tokens.
    par: Option<Par>,
    /// L1 (v3.0.425, B class, `ASTRAL_Q4_IQ_DQ=1`): the int8 activations of the IQ3_XXS / IQ3_S routed experts at most 8 tokens
    /// (`quantize(inp)`: 8 rows of hidden; SwiGLU's: 8 x top-k rows of inter), [`Gemv::launch_ids_dq`].
    iq_dq: Option<(QAct, QAct)>,
    /// L1 (v3.0.425, `ASTRAL_Q4_ROUTER_FUSE=1`): the counter of [`Qwen4Ops::router_fused`] (one u32, 0 between launches).
    router_cnt: Option<DeviceBuffer<u32>>,
}

struct Ops {
    gemv: Gemv,
    qw: QwenOps,
    q4: Qwen4Ops,
}

/// L1 (`ASTRAL_Q4_PAR=1`, launches of at most 8 tokens): independent work of a layer on a second lane, forked from and
/// joined back into the launch's stream with events (parallel branches inside a graph capture): the MoE's shared expert beside
/// the router and the routed experts, the GDN's `wab` beside `wqkvz`, the QSA's `attn_prep` beside the indexer. The same
/// kernels on the same inputs into disjoint buffers, so the same bits.
struct Par {
    lane: Stream,
    fork: Event,
    join: Event,
}

impl Par {
    fn new(ctx: &Arc<Context>) -> Result<Self> {
        Ok(Self { lane: Stream::new(ctx)?, fork: Event::new_untimed(ctx)?, join: Event::new_untimed(ctx)? })
    }

    /// `lane` waits for the work queued on `st` so far.
    fn fork(&self, st: &Stream) -> Result<()> {
        self.fork.record(st)?;
        self.lane.wait_event(&self.fork)
    }

    /// `st` waits for the work queued on `lane` so far.
    fn join(&self, st: &Stream) -> Result<()> {
        self.join.record(&self.lane)?;
        st.wait_event(&self.join)
    }
}

/// Q4-17R: the L2 weight read-ahead of decode and verify launches (`ASTRAL_Q4_AHEAD=<blocks>` for one-token
/// launches, off by default; `ASTRAL_Q4_AHEAD_V=<blocks>` for verify launches of 2 to 8 tokens, default the same;
/// `ASTRAL_Q4_AHEAD_MB`, default 64, caps the bytes one launch reads; L1 v3.0.426: `ASTRAL_Q4_AHEAD_VMAX=<t>`, default 8, limits
/// the verify read-ahead to launches of at most t tokens: it helps at 2 tokens and costs from 4). At a visit's start a
/// side lane reads the rest of the visit's dense weights (the mixer's output projection, the MoE
/// gated residual, the router and the shared expert), then the next visit's first (its gated residual
/// and the mixer's input projections), while the kernels before them leave bandwidth unused. Reads
/// only: the outputs are unchanged.
struct Ahead {
    lanes: [Stream; 2],
    fork: Event,
    join: [Event; 2],
    forked: [bool; 2],
    turn: DeviceBuffer<u32>,
    sink: DeviceBuffer<u32>,
    launches: u32,
    grid: u32,
    grid_v: u32,
    vmax: usize,
    budget: usize,
    /// Q4-19b: also read the HC mixers' BF16 up matrices (`ASTRAL_Q4_AHEAD_UP=1`).
    up: bool,
}

impl Ahead {
    fn from_env(ctx: &Arc<Context>) -> Result<Option<Self>> {
        let grid = match astral_core::settings::var("ASTRAL_Q4_AHEAD").as_deref() {
            Err(_) | Ok("0") => return Ok(None),
            Ok(v) => v.parse::<u32>().ok().filter(|g| (1..=1024).contains(g)).ok_or_else(|| bad(format!("ASTRAL_Q4_AHEAD={v} (0 to 1024 blocks)")))?,
        };
        let grid_v = match astral_core::settings::var("ASTRAL_Q4_AHEAD_V").as_deref() {
            Err(_) => grid,
            Ok(v) => v.parse::<u32>().ok().filter(|g| *g <= 1024).ok_or_else(|| bad(format!("ASTRAL_Q4_AHEAD_V={v} (0 to 1024 blocks)")))?,
        };
        let vmax = match astral_core::settings::var("ASTRAL_Q4_AHEAD_VMAX").as_deref() {
            Err(_) => 8,
            Ok(v) => v.parse::<usize>().ok().filter(|t| (1..=16).contains(t)).ok_or_else(|| bad(format!("ASTRAL_Q4_AHEAD_VMAX={v} (1 to 16 tokens)")))?,
        };
        let mb = match astral_core::settings::var("ASTRAL_Q4_AHEAD_MB").as_deref() {
            Err(_) => 64,
            Ok(v) => v.parse::<usize>().ok().filter(|m| (1..=1024).contains(m)).ok_or_else(|| bad(format!("ASTRAL_Q4_AHEAD_MB={v} (1 to 1024)")))?,
        };
        Ok(Some(Self {
            lanes: [Stream::new(ctx)?, Stream::new(ctx)?],
            fork: Event::new_untimed(ctx)?,
            join: [Event::new_untimed(ctx)?, Event::new_untimed(ctx)?],
            forked: [false; 2],
            turn: DeviceBuffer::from_slice(ctx, &[0u32; 64])?,
            sink: DeviceBuffer::from_slice(ctx, &[0u32; 64])?,
            launches: 0,
            grid,
            grid_v,
            vmax,
            budget: mb << 20,
            up: match astral_core::settings::var("ASTRAL_Q4_AHEAD_UP").as_deref() {
                Err(_) | Ok("0") => false,
                Ok("1") => true,
                Ok(v) => return Err(bad(format!("ASTRAL_Q4_AHEAD_UP={v} (0 or 1)"))),
            },
        }))
    }

    /// Queues the read of `tail` (the rest of this visit's layer) then `head` (the next visit's) on a lane
    /// forked from `stream`, up to the byte budget.
    fn launch(&mut self, q4: &Qwen4Ops, stream: &Stream, t: usize, tail: &Layer, head: Option<&Layer>) -> Result<()> {
        let grid = if t == 1 {
            self.grid
        } else if t <= self.vmax {
            self.grid_v
        } else {
            0
        };
        if grid == 0 {
            return Ok(());
        }
        let mut parts: Vec<AheadSpan> = Vec::with_capacity(AHEAD_SPANS);
        let mat = |m: &GemvMatrix, p: &mut Vec<AheadSpan>| {
            p.extend(AheadSpan::of(&m.qs));
            p.extend(AheadSpan::of(&m.aux));
        };
        match &tail.mixer {
            Mixer::Gdn { out, .. } => mat(out, &mut parts),
            Mixer::Qsa { wo, .. } => mat(wo, &mut parts),
        }
        mat(&tail.mlp_hc.dz, &mut parts);
        if self.up {
            parts.extend(AheadSpan::of(&tail.mlp_hc.up));
        }
        mat(&tail.moe.router, &mut parts);
        mat(&tail.moe.shared_gu, &mut parts);
        mat(&tail.moe.shared_down, &mut parts);
        if let Some(n) = head {
            mat(&n.attn_hc.dz, &mut parts);
            if self.up {
                parts.extend(AheadSpan::of(&n.attn_hc.up));
            }
            match &n.mixer {
                Mixer::Gdn { wqkvz, wab, .. } => {
                    mat(wqkvz, &mut parts);
                    mat(wab, &mut parts);
                }
                Mixer::Qsa { wqkvi, .. } => mat(wqkvi, &mut parts),
            }
        }
        let mut s = AheadSpans::default();
        let (mut count, mut bytes) = (0usize, 0usize);
        for p in parts {
            if count == AHEAD_SPANS || bytes + p.bytes() > self.budget {
                break;
            }
            s.set(count, p);
            count += 1;
            bytes += p.bytes();
        }
        if count == 0 {
            return Ok(());
        }
        self.launches = self.launches.wrapping_add(1);
        let lane = (self.launches & 1) as usize;
        self.fork.record(stream)?;
        self.lanes[lane].wait_event(&self.fork)?;
        q4.read_ahead(&self.lanes[lane], &s, count, &mut self.turn, self.launches, &mut self.sink, grid)?;
        self.forked[lane] = true;
        Ok(())
    }

    /// `stream` waits for the lanes forked since the last join.
    fn join(&mut self, stream: &Stream) -> Result<()> {
        for lane in 0..2 {
            if std::mem::take(&mut self.forked[lane]) {
                self.join[lane].record(&self.lanes[lane])?;
                stream.wait_event(&self.join[lane])?;
            }
        }
        Ok(())
    }
}

/// Q4-20: the largest launch replayed as a graph (verify steps: a DFlash2 block is 8). Scoring launches of up to lmax with
/// logits for every token stay eager: each length would hold a graph of its own.
const GRAPH_MAX_TOKENS: usize = 16;
/// L0 (`ASTRAL_Q4_ROUTE_LOG=1`): the visits whose routed ids the log keeps.
const ROUTE_LOG_VISITS: usize = 64;

/// Q4-20 (default off): with `ASTRAL_Q4_GRAPH=1` the first one-token launch with logits and nothing traced (no trace,
/// teacher, dump, MTP or loop) is captured as a CUDA graph and later ones replay it; with 2 also each shape of up to
/// lmax and [`GRAPH_MAX_TOKENS`] tokens with logits for all (verify steps), keyed by tokens and whether the state-only record is written. The launch's
/// inputs (embedding and PLE rows, position) are uploaded to fixed device buffers before it, every grid is fixed for one
/// token, and the read-ahead lanes join inside, so a replay runs the same kernels on the same buffers as an eager launch.
struct DecodeGraph {
    level: u8,
    /// Keyed by (tokens, logits rows, recording the state-only rows).
    execs: Vec<((usize, usize, bool), astral_gpu::GraphExec)>,
    replays: u64,
}

impl DecodeGraph {
    fn from_env() -> Result<Self> {
        let level = match astral_core::settings::var("ASTRAL_Q4_GRAPH").as_deref() {
            Err(_) | Ok("0") => 0,
            Ok("1") => 1,
            Ok("2") => 2,
            Ok(v) => return Err(bad(format!("ASTRAL_Q4_GRAPH={v} (0, 1 or 2)"))),
        };
        Ok(Self { level, execs: Vec::new(), replays: 0 })
    }
}

/// One layer's input and output streams over a whole prompt (`[tokens][streams * hidden]`), its
/// attention input (`[tokens][hidden]`) and, for a QSA layer, every token's kept blocks
/// (ascending): what [`Session::dump`] returns.
#[derive(Debug, Clone, Default)]
pub struct LayerDump {
    pub layer: usize,
    pub input: Vec<f32>,
    pub output: Vec<f32>,
    /// The tensor the visit's attention consumes: the gated mix of the normalised streams, after the
    /// PLE add (`TapStyle::NextAttnInput` reads it at visit `k + 1` for config id `k`).
    pub attn_in: Vec<f32>,
    pub kept: Vec<Vec<u32>>,
    /// Q4-17 (QSA block recall at long contexts): only `kept` is collected ([`Session::dump_kept`]).
    pub kept_only: bool,
}

/// Q4-21: the host rows of one launch ([`Session::prepare`]).
struct Staged {
    tokens: Vec<u32>,
    /// The PLE history before and after the tokens.
    hist_in: Vec<i64>,
    hist_out: Vec<i64>,
    emb: Vec<u16>,
    ple: Option<Vec<u8>>,
}

/// Where [`hc_step`] puts the attention input it mixes.
enum TapDst<'a> {
    None,
    /// Appended to a host vector (dumps; synchronises the stream).
    Host(&'a mut Vec<f32>),
    /// Q4-13: copied on the stream into column `col` of each token's row (`stride` floats) of `buf`.
    Device {
        buf: &'a mut DeviceBuffer<f32>,
        col: usize,
        stride: usize,
    },
}

/// Q4-13: the draft's taps of the last launch: row `t` of `cat` is `[slot 0 | slot 1 | ...]` of its
/// token `t`, slot `i` written by the plan visit whose [`super::plan::Tap`] has slot `i`.
struct Taps {
    cat: DeviceBuffer<f32>,
    stride: usize,
}

/// What a [`Session::trace`] run returns.
#[derive(Debug, Clone, Default)]
pub struct Trace {
    /// Logits of every position, `[tokens][vocab]`.
    pub logits: Vec<f32>,
    /// Each layer's output streams, `[tokens][streams * hidden]`.
    pub layer_out: Vec<Vec<f32>>,
    /// Kept positions per QSA layer (layer index, per token).
    pub kept: Vec<(usize, Vec<Vec<usize>>)>,
    /// LQ-R02b: each visit's router logits, `[tokens][experts]`.
    pub router: Vec<Vec<f32>>,
}

/// Deliberate faults for the Q4-12 negative controls: each must make the transaction test fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TxnFault {
    #[default]
    None,
    /// Commit / roll back without restoring the GDN conv tails and recurrences.
    SkipGdnRestore,
    /// Commit / roll back without restoring the PLE conv histories.
    SkipPleRestore,
    /// Restore, then move the boundary without replaying the accepted tokens.
    SkipReplay,
    /// LQ-R02: restore only the GDN slots of trunk (pass 0) visits, not those of a loop's extra passes.
    SkipExtraPassRestore,
    /// LQ-PW05 (state-only commit): redo the state updates for one row more than was kept.
    StateOverrun,
    /// LQ-PW05 (state-only commit): leave the PLE token history where the snapshot had it.
    SkipPleHistory,
}

/// LQ-PW05: how [`Session::commit`] keeps a partly accepted step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CommitMode {
    /// Restore the snapshot and run the kept tokens through the whole network again (Q4-12; `ASTRAL_STATE_COMMIT=0`).
    Replay,
    /// Restore the snapshot and redo only the in-place state updates of the kept tokens from the verify's recorded
    /// inputs: each GDN visit's conv tail and recurrence, each PLE visit's conv history, the PLE token history.
    /// Nothing else holds state past a launch: QSA keys and values beyond the boundary are masked by position and
    /// rewritten by the next launch before any query sees them. The default (LQ-PW05).
    #[default]
    StateOnly,
}

/// LQ-PW05: the inputs of the in-place state updates of a verify's rows, recorded in [`CommitMode::StateOnly`].
struct Record {
    /// Per GDN visit, in plan order: the qkvz rows (`[lmax][qkv + z]`) and the a / b rows (`[lmax][2 vh]`).
    gdn: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    /// Per PLE visit, in plan order: the conv input rows (`[lmax][streams * hidden]`).
    ple: Vec<DeviceBuffer<f32>>,
    /// Rows the last verify recorded (0: none).
    rows: usize,
}

/// Q4-24: `(dst_elem_off, src_byte_off, elems)` for each active raw tail row of a QSA layer at `pos`.
fn raw_tail_scatter_ops(pos: u32, compress: usize, index_head_dim: usize, ring_rows: usize, part_off: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let n = pos as usize;
    let open = n % compress;
    (0..open).map(move |j| {
        let p = n - open + j;
        ((p % ring_rows) * index_head_dim, part_off + j * index_head_dim * size_of::<f32>(), index_head_dim)
    })
}

// The worker performs prepare synchronously, joining its readers before recording the elapsed time.
thread_local! {
    static HOST_ROWS: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

fn record_host_rows(ns: u64) {
    HOST_ROWS.with(|rows| {
        let [n, total, longest] = rows.get();
        rows.set([n + 1, total.saturating_add(ns), longest.max(ns)]);
    });
}

/// Calls, total ms and longest ms on this worker since its previous drain.
pub fn take_host_rows() -> (u64, f64, f64) {
    let [n, ns, max] = HOST_ROWS.with(|rows| rows.take());
    (n, ns as f64 / 1e6, max as f64 / 1e6)
}

#[test]
fn host_read_windows_are_worker_local() {
    record_host_rows(2_000_000);
    let b = std::thread::spawn(|| {
        record_host_rows(5_000_000);
        take_host_rows()
    });
    record_host_rows(3_000_000);
    assert_eq!(b.join().unwrap(), (1, 5.0, 5.0));
    assert_eq!(take_host_rows(), (2, 5.0, 3.0));
    assert_eq!(take_host_rows(), (0, 0.0, 0.0));
}

impl Session {
    /// Reads in the last merged verify, in input share order (including empty shares).
    pub fn share_host_rows(&self, index: usize) -> (u64, f64, f64) {
        self.share_reads.get(index).copied().unwrap_or_default()
    }
}

/// The host tables' files mapped (`ASTRAL_Q4_ROW_MAP`, default on): prefill and decode rows are copied without system calls.
struct RowMaps {
    maps: Vec<astral_gpu::FileMap>,
    /// Which map the embedding table and each part of the PLE table is in, its first byte there and its length.
    emb: (usize, usize, usize),
    parts: Vec<(usize, usize, usize)>,
}

impl RowMaps {
    fn from_locs(set: &SafetensorsSet, emb_loc: &TensorLoc, ple_parts: &[TensorLoc]) -> Result<Self> {
        let (mut maps, mut shards) = (Vec::new(), Vec::new());
        let mut at = |l: &TensorLoc| -> Result<(usize, usize, usize)> {
            let (shard, f) = set.file_of(l)?;
            let i = match shards.iter().position(|&s| s == shard) {
                Some(i) => i,
                None => {
                    maps.push(astral_gpu::FileMap::new(f)?);
                    shards.push(shard);
                    shards.len() - 1
                }
            };
            Ok((i, l.tensor().offset as usize, l.tensor().len as usize))
        };
        let emb = at(emb_loc)?;
        let parts = ple_parts.iter().map(&mut at).collect::<Result<Vec<_>>>()?;
        Ok(Self { maps, emb, parts })
    }

    fn new(w: &Weights) -> Result<Self> {
        let ple_parts = w.layers.iter().find_map(|l| l.ple.as_ref()).map_or(&[][..], |p| p.parts.as_slice());
        Self::from_locs(&w.set, &w.emb_loc, ple_parts)
    }

    fn row(&self, (map, first, len): (usize, usize, usize), start: usize, n: usize) -> Option<&[u8]> {
        if start.checked_add(n)? > len {
            return None;
        }
        self.maps.get(map)?.get(first + start..first + start + n)
    }
}

/// Reusable page-locked host staging buffers for stream-ordered async transfers on `Session::stream`.
struct SessionPin {
    emb: PinnedBuffer<u16>,
    ple: PinnedBuffer<u8>,
    pos: PinnedBuffer<i32>,
    choice: PinnedBuffer<i32>,
}

pub struct Session {
    pub w: Weights,
    stream: Stream,
    ops: Ops,
    /// Q4-17f: the kernel modules, shared with the DFlash2 draft (one copy of each module on the device).
    reg: KernelRegistry,
    plan: ExecutionPlan,
    /// GDN and QSA state slots, indexed by `Visit::state_slot`.
    gdn: Vec<MixState>,
    qsa: Vec<MixState>,
    /// PLE conv histories, one per PLE visit, in visit order.
    ple_conv: Vec<DeviceBuffer<f32>>,
    ple_history: Vec<i64>,
    /// Q4-21 (`ASTRAL_Q4_PF_OVERLAP=1`): the next prefill launch's tokens ([`Self::prefill_chunks`]) and their host rows, built
    /// while the current launch runs ([`Self::upload`]).
    pf_overlap: bool,
    /// Set only around an unmarked, non-final [`Session::prefill_next`] launch. Other zero-logit
    /// launches (including score and speculative replay) still run every layer in full.
    pf_last_state: bool,
    prefetch: Option<Vec<u32>>,
    staged: Option<Staged>,
    share_reads: [(u64, f64, f64); SEGS_MAX],
    /// Q4-21 (`ASTRAL_Q4_DFEED_TAIL=1`): a prefill feeds the DFlash2 draft only the window + block rows before each stop (a mark
    /// or its end): a proposal there or later reads no older row ([`Self::prefill_chunks`]).
    dfeed_tail: bool,
    /// Set only for the duration of a plain prefill launch, including its draft feed.
    dfeed: DraftFeed,
    /// Reusable page-locked host staging buffers for stream-ordered async uploads and greedy readback.
    pin: SessionPin,
    s: Scratch,
    pub capacity: u32,
    pub pos: u32,
    ctx: Arc<Context>,
    /// The committed boundary and the open speculative step; `pos` equals its `committed` when no
    /// step is open, and the step's end while one is.
    txn: StateTxn,
    /// Allocated by the first [`Session::verify`] (plain sessions do not pay for it).
    snap: Option<Snapshot>,
    /// A single verify's anchor and drafts. Merged verifies keep their tokens in each share.
    pending: Vec<u32>,
    /// Set while a launch or a restore runs; still set after one failed part-way.
    poisoned: bool,
    pub fault: TxnFault,
    /// The indexer score cap the session was sized with (for its ledger).
    score_bytes: u64,
    /// LQ-R01: the loop of a looped plan, its per-launch buffers, and each visit's pass.
    lw: Option<LoopWeights>,
    ls: Option<LoopScratch>,
    pass: Vec<u32>,
    /// Q4-13: the draft's taps of the last launch, and the draft they feed.
    taps: Option<Taps>,
    draft: Option<GpuDraft>,
    /// LQ-PW05: how a partly accepted step is kept, the verify's record (allocated by the first verify in
    /// state-only mode), and whether the running launch records.
    commit_mode: CommitMode,
    rec: Option<Record>,
    recording: bool,
    /// Q4-14: the `*_greedy` calls pick on the GPU (`ASTRAL_GPU_GREEDY=0`: the host picks from copied logits).
    gpu_greedy: bool,
    /// Q4-13M: the native MTP draft.
    mtp: Option<MtpDraft>,
    /// Q4-17b: the trunk's QSA K / V are FP8 (`ASTRAL_Q4_KV=fp8`); the MTP draft's stay f16.
    kv8: bool,
    /// Q4-17R: the L2 weight read-ahead (`ASTRAL_Q4_AHEAD`).
    ahead: Option<Ahead>,
    /// Q4-20: the captured one-token launch (`ASTRAL_Q4_GRAPH=1`).
    graph: DecodeGraph,
    /// Q4-18: the run the state belongs to (a checkpoint of another run does not match the QSA rows): numbered from `runs`.
    run: RunId,
    /// Runs begun so far on this session, by whichever state.
    runs: Runs,
    /// KV-1 (`ASTRAL_Q4_KVPOOL`, [`Session::enable_pool`]): the block pool, and the current state's range.
    kvp: Option<KvPool>,
    mem: Option<SlotMem>,
    lazy: Option<Lazy>,
    unmade: Unmade,
    /// KV-3 (`ASTRAL_Q4_LAZY_DRAFT=1`): the kept rows of launch `nth` (`taps_nth`) whose context rows the draft's ring lacks: the next proposal
    /// writes them first. The taps hold them until the next launch, before which they are written at the latest.
    unfed: Unmade,
    taps_nth: u64,
    dlazy: bool,
    row_maps: Option<RowMaps>,
}

/// Element counts shared by the initial allocation and the CPU pool inspection.
struct StateSizes {
    qkvw: usize,
    conv: usize,
    ssm: usize,
    raw: usize,
    bkeys: usize,
    ple: usize,
}

impl StateSizes {
    fn new(s: &Qwen4Spec, capacity: u32, tmax: usize) -> Result<Self> {
        let overflow = || bad("state buffer size overflow".into());
        let (g, q, p) = (&s.gdn, &s.qsa, &s.ple);
        let qkvw = u32::try_from(g.conv_channels()).map_err(|_| overflow())? as usize;
        let hist = (p.conv_kernel - 1).checked_mul(p.dilation).ok_or_else(overflow)?;
        let tmax = u32::try_from(tmax).map_err(|_| overflow())?;
        let ring = indexer_ring_rows(u64::from(capacity), u64::from(tmax), u64::from(q.compress)) as usize;
        let product = |dims: &[usize]| dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(overflow);
        Ok(Self {
            qkvw,
            conv: product(&[(g.conv_kernel - 1) as usize, qkvw])?,
            ssm: product(&[g.value_heads as usize, g.value_dim as usize, g.value_dim as usize])?,
            raw: product(&[ring, q.index_head_dim as usize])?,
            bkeys: product(&[(capacity / q.compress) as usize, idx_key_len(q.index_head_dim as usize)?])?,
            ple: product(&[hist as usize, s.hidden as usize, s.hc.streams as usize])?.max(1),
        })
    }
}

// Both single-verify paths save every row in pending before a step can be closed.
// A merged step must stay open for commit_share, even on the session's own state.
fn single_txn(txn: &mut StateTxn, pending_rows: usize) -> Result<&mut StateTxn> {
    if txn.open_step().is_some_and(|step| step.rows != pending_rows as u64) {
        return Err(bad("a merged step must be committed with commit_share".into()));
    }
    Ok(txn)
}

impl Session {
    /// A session for `capacity` positions, launching up to `tmax` tokens at a time, with logits
    /// for up to `lmax` positions per launch ([`Session::trace`] needs `lmax >= tokens`).
    pub fn new(ctx: &Arc<Context>, w: Weights, capacity: u32, tmax: usize, lmax: usize) -> Result<Self> {
        Self::new_with_score_cap(ctx, w, capacity, tmax, lmax, INDEXER_SCORE_BYTES)
    }

    /// [`Session::new`] with the indexer score buffer capped at `score_bytes` (at least one query's
    /// row): a smaller cap only splits the scoring into more groups, the kept blocks are the same.
    pub fn new_with_score_cap(ctx: &Arc<Context>, w: Weights, capacity: u32, tmax: usize, lmax: usize, score_bytes: u64) -> Result<Self> {
        Self::build(ctx, w, None, capacity, tmax, lmax, score_bytes)
    }

    /// LQ-R01: a session running the looped plan of `lw` (its core repeated `lw.passes` times, every
    /// visit with state of its own); otherwise as [`Session::new_with_score_cap`].
    pub fn new_looped(ctx: &Arc<Context>, w: Weights, lw: LoopWeights, capacity: u32, tmax: usize, lmax: usize, score_bytes: u64) -> Result<Self> {
        Self::build(ctx, w, Some(lw), capacity, tmax, lmax, score_bytes)
    }

    fn build(ctx: &Arc<Context>, w: Weights, lw: Option<LoopWeights>, capacity: u32, tmax: usize, lmax: usize, score_bytes: u64) -> Result<Self> {
        let s = w.spec.clone();
        let c = s.qsa.compress;
        if capacity == 0 || !capacity.is_multiple_of(c) || tmax == 0 || lmax == 0 || lmax > tmax {
            return Err(bad(format!("capacity {capacity} (a multiple of {c}), tmax {tmax}, lmax {lmax}")));
        }
        let reg = KernelRegistry::load(ctx)?;
        let mut gemv = Gemv::new(&reg)?;
        gemv.set_launch_invariant(true);
        // LQ-PW04 (PASS, v3.0.215): BF16 launches that share one matrix from n = 2048 up read each weight row once for up to
        // 8 slots; every output bit is the warp-per-row kernel's. ASTRAL_SHARED_ROWS overrides it (1 turns it off).
        if astral_core::settings::var_os("ASTRAL_SHARED_ROWS").is_none() {
            gemv.set_shared_rows(8, 2048)?;
        }
        // Q4-21 (ASTRAL_Q4_DENSE_S8=1): the int8 activations of the large dense launches, tmax rows of the widest dense input.
        if gemv.dense_s8() {
            let kmax = s.hidden.max(s.qsa.heads * s.qsa.head_dim).max(s.gdn.value_heads * s.gdn.value_dim);
            gemv.reserve_s8_workspace(ctx, kmax, tmax as u32)?;
        }
        gemv.reserve_q6_workspace(w.q6_max);
        let ops = Ops { gemv, qw: QwenOps::new(&reg)?, q4: Qwen4Ops::new(&reg)? };
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, n.max(1));
        let (h, st, r) = (s.hidden as usize, s.hc.streams as usize, s.hc.lowrank as usize);
        let sh = st * h;
        let (vh, dv) = (s.gdn.value_heads as usize, s.gdn.value_dim as usize);
        let sizes = StateSizes::new(&s, capacity, tmax)?;
        let qkvw = sizes.qkvw;
        let q = &s.qsa;
        let (heads, kvh, hd, ih, idim) = (q.heads as usize, q.kv_heads as usize, q.head_dim as usize, q.index_heads as usize, q.index_head_dim as usize);
        let qrow = (2 * heads + 2 * kvh) * hd + (ih + 1) * idim;
        let (k, ex, inter, si) = (s.moe.top_k as usize, s.moe.experts as usize, s.moe.inter as usize, s.moe.shared_inter as usize);
        let e = s.ple.embed_dim as usize;
        let nbmax = (capacity / c) as usize;
        let score_rows = indexer_score_rows(tmax as u64, nbmax as u64, score_bytes) as usize;
        let kb = q.block_topk() as usize;
        // Q4-17b (default f16): ASTRAL_Q4_KV=fp8 keeps the trunk's QSA K / V in FP8 E4M3 (see QsaKv).
        let kv8 = match astral_core::settings::var("ASTRAL_Q4_KV").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("f16") => false,
            Ok("fp8") => true,
            v => return Err(bad(format!("ASTRAL_Q4_KV={v:?}: want f16 or fp8"))),
        };
        let plan = match &lw {
            None => ExecutionPlan::trunk(&s, None),
            Some(l) => ExecutionPlan::looped(&s, l.core.clone(), l.passes),
        }
        .map_err(bad)?;
        let pass: Vec<u32> = (0..plan.visits.len()).map(|i| plan.pass_of(i)).collect();
        let ls = match &lw {
            None => None,
            Some(l) => Some(LoopScratch { anchor: z(tmax * sh)?, exit: z(tmax * sh)?, cat: z(tmax * 2 * sh)?, lr: z(tmax * l.rank())?, delta: z(tmax * sh)?, shat: z(tmax * sh)? }),
        };
        let slots = plan.check(&s).map_err(bad)?;
        if plan.visits.iter().any(|v| v.weight_layer as usize >= w.layers.len()) {
            return Err(bad(format!("plan visits a weight layer beyond the {} loaded", w.layers.len())));
        }
        // Allocated in visit order (for the trunk: the order of the per-layer loop this replaced).
        let (mut gdn, mut qsa): (Vec<Option<MixState>>, Vec<Option<MixState>>) = ((0..slots.gdn).map(|_| None).collect(), (0..slots.qsa).map(|_| None).collect());
        let mut ple_conv = Vec::with_capacity(slots.ple);
        for v in &plan.visits {
            match v.kind {
                LayerKind::Gdn => gdn[v.state_slot as usize] = Some(MixState::Gdn { conv: z(sizes.conv)?, ssm: z(sizes.ssm)? }),
                LayerKind::Qsa => qsa[v.state_slot as usize] = Some(MixState::Qsa { kv: QsaKv::new(ctx, capacity as usize, kvh, hd, kv8)?, raw: z(sizes.raw)?, bkeys: z(sizes.bkeys)? }),
            }
            if v.ple_inject {
                ple_conv.push(z(sizes.ple)?);
            }
        }
        // check() guarantees every slot has exactly one owner.
        let (gdn, qsa): (Vec<MixState>, Vec<MixState>) = (gdn.into_iter().flatten().collect(), qsa.into_iter().flatten().collect());
        let t = tmax;
        let flag = |name: &str| -> Result<bool> {
            match astral_core::settings::var(name).as_deref() {
                Err(_) | Ok("0") => Ok(false),
                Ok("1") => Ok(true),
                Ok(v) => Err(bad(format!("{name}={v} (0 or 1)"))),
            }
        };
        let flag_on = |name: &str| -> Result<bool> {
            match astral_core::settings::var(name).as_deref() {
                Err(_) | Ok("1") => Ok(true),
                Ok("0") => Ok(false),
                Ok(v) => Err(bad(format!("{name}={v} (0 or 1)"))),
            }
        };
        let hc_mma = flag("ASTRAL_Q4_HC_MMA")?;
        let hc_fuse = hc_mma && flag("ASTRAL_Q4_HC_FUSE")?;
        // Q4-21: under ASTRAL_Q4_MOE_NOREP=1 every launch of more than 8 tokens takes P1's MoE without rep_rows, so the
        // replicated input rows are only needed up to 8 tokens and the P1 activations hold one row per token.
        let p1_moe = ops.gemv.p1_prefill().1 && (ops.gemv.iq_mma() || w.layers.iter().all(|l| l.moe.gate_up.ty == GemvType::Nvfp4 && l.moe.down.ty == GemvType::Nvfp4));
        let norep = p1_moe && astral_core::settings::var_os("ASTRAL_Q4_MOE_NOREP").is_some_and(|v| v == "1");
        let planes = planes::for_session(&ops.gemv, &plan, &w, tmax, lw.is_some(), norep)?;
        // Q4-21 (ASTRAL_Q4_SCRATCH_ALIAS=1): the routed-MoE, PLE, GDN and QSA scratch groups are carved from one VMM range at
        // the same offset (the PLE group after the MoE's `y`, which the PLE step also uses), so they share device memory (about
        // 240 KB per token of tmax). Each group is written before it is read within its own phase of a layer (PLE, mixer,
        // MoE), and nothing reads one group's buffers in another phase (the state-only records are copied inside the phase).
        let alias = flag("ASTRAL_Q4_SCRATCH_ALIAS")?;
        let scope = if alias { Some(ctx.bump_scope(1 << 34)?) } else { None };
        let mark = scope.as_ref().map(|s| s.carved()).transpose()?.unwrap_or(0);
        let mut group_end = 0usize;
        let next_group = |end: &mut usize| -> Result<()> {
            if let Some(s) = &scope {
                *end = (*end).max(s.carved()?);
                // The groups are used in disjoint phases of a layer (see above).
                s.set_carved(mark)?;
            }
            Ok(())
        };
        // The routed MoE's `y` first: the PLE step (layer start) writes `y` and its own group together, so the PLE group goes
        // right after `y`, over the rest of the MoE group (unused in that phase).
        let moe_y = z(t * k * h)?;
        let after_y = scope.as_ref().map(|s| s.carved()).transpose()?.unwrap_or(0);
        let moe_g = (
            z(t * ex)?,
            DeviceBuffer::<i32>::zeroed(ctx, t * k)?,
            DeviceBuffer::<i32>::zeroed(ctx, t * k)?,
            DeviceBuffer::<i32>::zeroed(ctx, ex + 1)?,
            match ops.gemv.p1_prefill().1 {
                true => Some(P1Moe {
                    qx: planes.qx.allocate(ctx, h as u32, (if norep { t } else { t * k }) as u32)?,
                    qa: planes.qa.allocate(ctx, inter as u32, (t * k) as u32)?,
                    items: DeviceBuffer::zeroed(ctx, 3 * (ex + (t * k).div_ceil(astral_kernels::ops::MMA_TOKENS)))?,
                    // Q4-21 (ASTRAL_Q4_IQ_T128 / _T256): the same work list in items of up to 128 (or 256) slots, for the IQ int8 kernels.
                    items128: DeviceBuffer::zeroed(ctx, 3 * (ex + (t * k).div_ceil(128)))?,
                    idx: DeviceBuffer::zeroed(ctx, t * k)?,
                    xtok: DeviceBuffer::zeroed(ctx, t * k)?,
                    norep,
                    swq8: flag("ASTRAL_Q4_SWQ8")?,
                }),
                false => None,
            },
            z(t * k)?,
            z(if norep { t.min(8) * k * h } else { t * k * h })?,
            z(t * k * 2 * inter)?,
            z(t * k * inter)?,
            z(t * (2 * si + 1))?,
            z(t * si)?,
            z(t * h)?,
        );
        next_group(&mut group_end)?;
        if let Some(s) = &scope {
            group_end = group_end.max(s.carved()?);
            s.set_carved(after_y)?;
        }
        let ple_g = (z(t * e)?, z(t * h)?, z(t * sh)?);
        next_group(&mut group_end)?;
        let gdn_g = (z(t * (qkvw + vh * dv))?, z(t * 2 * vh)?, z(t * qkvw)?, z(t * vh)?, z(t * vh)?, z(t * vh * dv)?, z(t * vh * dv)?);
        next_group(&mut group_end)?;
        let qsa_g = (
            z(t * qrow)?,
            z(t * heads * hd)?,
            z(t * heads * hd)?,
            z(t * heads * hd)?,
            z(t * ih * idim)?,
            z(score_rows * nbmax)?,
            DeviceBuffer::<i32>::zeroed(ctx, t * kb)?,
            DeviceBuffer::<i32>::zeroed(ctx, t)?,
            z(sparse_workspace(t.min(SPARSE_ROWS) as u32, heads as u32, sparse_max_splits(kb as u32)))?,
        );
        next_group(&mut group_end)?;
        if let Some(s) = scope {
            // Past every group, so nothing carved later aliases them (and the scope ends here).
            s.set_carved(group_end)?;
            s.finish()?;
        }
        let sc = Scratch {
            tmax,
            lmax,
            alias,
            hca: z(if hc_mma { t * r } else { 0 })?,
            hcd: z(if hc_mma && !(hc_fuse && st == 4) { t * sh } else { 0 })?,
            hc_mma,
            hc_fuse,
            hc_irms: flag("ASTRAL_Q4_HC_IRMS")?,
            n_ready: false,
            hc_lazy: flag("ASTRAL_Q4_HC_LAZY")?,
            preq: flag("ASTRAL_Q4_PREQ")?,
            rec_direct: flag("ASTRAL_Q4_REC_DIRECT")?,
            iq_swq: flag("ASTRAL_Q4_IQ_SWQ")?,
            comb_inj: flag("ASTRAL_Q4_COMB_INJ")?,
            comb_rms: flag("ASTRAL_Q4_COMB_RMS")?,
            qx_share: flag("ASTRAL_Q4_QX_SHARE")?,
            comb_defer: None,
            mix_q: flag("ASTRAL_Q4_MIX_Q")?,
            mixq_want: None,
            mixq_fill: None,
            mixq_qx: false,
            n_lazy: false,
            hinv: z(t * st)?,
            p1_router: flag("ASTRAL_Q4_P1_ROUTER")?,
            emb: DeviceBuffer::zeroed(ctx, t * h)?,
            x: z(t * sh)?,
            xb: if flag("ASTRAL_Q4_PF_F16S")? { Some(DeviceBuffer::zeroed(ctx, t * sh)?) } else { None },
            xbf: false,
            n: z(t * sh)?,
            dz: z(t * (r + st))?,
            inp: z(t * h)?,
            inj: z(t * st)?,
            o: z(t * h)?,
            qkvz: gdn_g.0,
            ab: gdn_g.1,
            qkvc: gdn_g.2,
            beta: gdn_g.3,
            g: gdn_g.4,
            core: gdn_g.5,
            gn: gdn_g.6,
            qkvi: qsa_g.0,
            q: qsa_g.1,
            gate: qsa_g.2,
            attn: qsa_g.3,
            qi: qsa_g.4,
            scores: qsa_g.5,
            kept: qsa_g.6,
            nkept: qsa_g.7,
            work: qsa_g.8,
            ple_rows: DeviceBuffer::zeroed(ctx, t * e)?,
            em: ple_g.0,
            value: ple_g.1,
            line: ple_g.2,
            rl: moe_g.0,
            ids: moe_g.1,
            sort_order: moe_g.2,
            sort_start: moe_g.3,
            p1: moe_g.4,
            rw: moe_g.5,
            xr: moe_g.6,
            gu: moe_g.7,
            act: moe_g.8,
            y: moe_y,
            sgu: moe_g.9,
            sact: moe_g.10,
            sy: moe_g.11,
            zero_ids: DeviceBuffer::zeroed(ctx, t)?,
            pos: DeviceBuffer::zeroed(ctx, t.div_ceil(SPARSE_ROWS))?,
            logits: z(lmax * s.vocab as usize)?,
            choice: DeviceBuffer::zeroed(ctx, lmax)?,
            choice_part: DeviceBuffer::zeroed(ctx, (lmax.min(astral_kernels::qwen4::ARGMAX_MB_ROWS as usize) * astral_kernels::qwen4::ARGMAX_MB_P as usize * 2).max(1))?,
            cand: None,
            sample_sel: flag_on("ASTRAL_Q4_SAMPLE_SEL")?,
            cand_sel: None,
            cand_ahead: flag("ASTRAL_Q4_CAND_AHEAD")?,
            cand_ask: None,
            route_log: match flag("ASTRAL_Q4_ROUTE_LOG")? {
                true => Some(DeviceBuffer::zeroed(ctx, ROUTE_LOG_VISITS * lmax * s.moe.top_k as usize)?),
                false => None,
            },
            route_visit: ROUTE_LOG_VISITS,
            route_force: None,
            par: if flag("ASTRAL_Q4_PAR")? { Some(Par::new(ctx)?) } else { None },
            iq_dq: if flag("ASTRAL_Q4_IQ_DQ")? { Some((QAct::new(ctx, h as u32, 8)?, QAct::new(ctx, inter as u32, (8 * k) as u32)?)) } else { None },
            router_cnt: if ops.q4.router_fuse() { Some(DeviceBuffer::zeroed(ctx, 1)?) } else { None },
        };
        let ple_history = vec![i64::from(s.eos[0]); (s.ple.ngram - 1) as usize];
        let pf_overlap = astral_core::settings::var_os("ASTRAL_Q4_PF_OVERLAP").is_some_and(|v| v == "1");
        let pin = SessionPin {
            emb: PinnedBuffer::zeroed(ctx, sc.tmax * s.hidden as usize)?,
            ple: PinnedBuffer::zeroed(ctx, sc.tmax * s.ple.embed_dim as usize)?,
            pos: PinnedBuffer::zeroed(ctx, sc.tmax.div_ceil(SPARSE_ROWS))?,
            choice: PinnedBuffer::zeroed(ctx, lmax)?,
        };
        // LQ-PW05 (PASS, v3.0.219): partly accepted steps are kept state-only by default; ASTRAL_STATE_COMMIT=0 replays.
        let commit_mode = match astral_core::settings::var("ASTRAL_STATE_COMMIT").ok().as_deref() {
            None | Some("1") => CommitMode::StateOnly,
            Some("0") => CommitMode::Replay,
            Some(v) => return Err(bad(format!("ASTRAL_STATE_COMMIT={v} (0 or 1)"))),
        };
        let gpu_greedy = match astral_core::settings::var("ASTRAL_GPU_GREEDY").ok().as_deref() {
            None | Some("1") => true,
            Some("0") => false,
            Some(v) => return Err(bad(format!("ASTRAL_GPU_GREEDY={v} (0 or 1)"))),
        };
        let stream = Stream::new(ctx)?;
        // L4 (ASTRAL_Q4_DENSE_Q6=1): the main stream's six-bit unpack workspace now, not in the first prefill.
        if w.q6_max > 0 {
            ops.gemv.reserve_q6_stream(&stream)?;
        }
        let lazy = Lazy::from_env(ctx, &reg, &w.spec, &plan, &sc, capacity, kv8, lw.is_some())?;
        let mut runs = Runs::default();
        let run = runs.start();
        Ok(Self {
            w,
            stream,
            ops,
            reg,
            plan,
            gdn,
            qsa,
            ple_conv,
            ple_history,
            pf_overlap,
            pf_last_state: false,
            prefetch: None,
            staged: None,
            share_reads: [(0, 0.0, 0.0); SEGS_MAX],
            dfeed_tail: astral_core::settings::var_os("ASTRAL_Q4_DFEED_TAIL").is_some_and(|v| v == "1"),
            dfeed: DraftFeed::default(),
            pin,
            s: sc,
            capacity,
            pos: 0,
            ctx: ctx.clone(),
            txn: StateTxn::new(u64::from(capacity)),
            snap: None,
            pending: Vec::new(),
            poisoned: false,
            fault: TxnFault::None,
            score_bytes,
            kv8,
            lw,
            ls,
            pass,
            taps: None,
            draft: None,
            commit_mode,
            rec: None,
            recording: false,
            gpu_greedy,
            mtp: None,
            ahead: Ahead::from_env(ctx)?,
            graph: DecodeGraph::from_env()?,
            run,
            runs,
            kvp: None,
            mem: None,
            lazy,
            unmade: Unmade::default(),
            unfed: Unmade::default(),
            taps_nth: 0,
            dlazy: false,
            row_maps: None,
        })
    }

    /// Q4-20: how many one-token launches replayed the captured graph.
    pub fn graph_replays(&self) -> u64 {
        self.graph.replays
    }

    /// Q4-14: whether the `*_greedy` calls pick on the GPU.
    pub fn gpu_greedy(&self) -> bool {
        self.gpu_greedy
    }

    /// LQ-PW05: how [`Session::commit`] keeps a partly accepted step.
    pub fn commit_mode(&self) -> CommitMode {
        self.commit_mode
    }

    /// LQ-PW05: sets the commit mode between steps (refused while a step is open: its record follows the mode).
    pub fn set_commit_mode(&mut self, m: CommitMode) -> Result<()> {
        if self.txn.open_step().is_some() {
            return Err(bad("the commit mode changes only between steps".into()));
        }
        self.commit_mode = m;
        Ok(())
    }

    /// LQ-PW05: bytes the state-only record holds (0 until a verify in that mode allocates it).
    pub fn record_bytes(&self) -> u64 {
        self.rec.as_ref().map_or(0, |r| r.gdn.iter().map(|(a, b)| (a.bytes() + b.bytes()) as u64).sum::<u64>() + r.ple.iter().map(|p| p.bytes() as u64).sum::<u64>())
    }

    /// The plan this session executes.
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    /// L0 (`ASTRAL_Q4_ROUTE_LOG=1`): per visit, the distinct routed experts of the last launch of `rows` rows (at most lmax);
    /// None without the log.
    pub fn route_distinct(&self, rows: usize) -> Result<Option<Vec<usize>>> {
        let distinct = |mut e: Vec<i32>| {
            e.sort_unstable();
            e.dedup();
            e.len()
        };
        Ok(self.route_ids(rows)?.map(|v| v.into_iter().map(distinct).collect()))
    }

    /// L0 (`ASTRAL_Q4_ROUTE_LOG=1`): per visit, the routed ids of the last launch of `rows` rows (at most lmax), top-k a row in
    /// row order; None without the log.
    pub fn route_ids(&self, rows: usize) -> Result<Option<Vec<Vec<i32>>>> {
        let Some(rl) = self.s.route_log.as_ref() else {
            return Ok(None);
        };
        let (lm, k) = (self.s.lmax, self.w.spec.moe.top_k as usize);
        if rows == 0 || rows > lm {
            return Err(bad(format!("route log: {rows} rows (lmax {lm})")));
        }
        self.stream.synchronize()?;
        let v = rl.to_vec()?;
        let n = self.plan.visits.len().min(ROUTE_LOG_VISITS);
        Ok(Some((0..n).map(|i| v[i * lm * k..i * lm * k + rows * k].to_vec()).collect()))
    }

    /// Diagnostics (cost measurements only: the outputs mean nothing): launches of at most lmax rows run these routed experts
    /// (per visit, top-k a row in row order, repeated to lmax rows) with the router's weights. The first call drops the captured
    /// graphs; later ones only write the buffer they read.
    pub fn force_routes(&mut self, ids: &[Vec<i32>]) -> Result<()> {
        let (lm, k, ex) = (self.s.lmax, self.w.spec.moe.top_k as usize, self.w.spec.moe.experts as i32);
        let unfit = |v: &Vec<i32>| v.is_empty() || !v.len().is_multiple_of(k) || v.iter().any(|e| !(0..ex).contains(e));
        if ids.len() != self.plan.visits.len() || ids.len() > ROUTE_LOG_VISITS || ids.iter().any(unfit) {
            return Err(bad(format!("force_routes: {} visits, each needs rows of {k} ids below {ex}", ids.len())));
        }
        let mut v = vec![0i32; ROUTE_LOG_VISITS * lm * k];
        for (dst, src) in v.chunks_mut(lm * k).zip(ids) {
            dst.iter_mut().zip(src.iter().cycle()).for_each(|(d, s)| *d = *s);
        }
        self.stream.synchronize()?;
        if let Some(b) = self.s.route_force.as_mut() {
            return b.copy_from_slice(&v);
        }
        self.clear_graphs();
        self.s.route_force = Some(DeviceBuffer::from_slice(&self.ctx, &v)?);
        Ok(())
    }

    /// PW-04: the GEMV's shared-matrix setting `(rows, min_n)` ([`Gemv::set_shared_rows`]; `ASTRAL_SHARED_ROWS`,
    /// default `(8, 2048)`). It changes only the time: every output bit is the same at any setting.
    pub fn gemv_shared(&self) -> (u32, u32) {
        self.ops.gemv.shared_rows()
    }

    /// Q4-14b: whether launches of more than one token group the routed experts' slots ([`Gemv::set_moe_group`];
    /// `ASTRAL_MOE_GROUP`, default on). Only the time changes.
    pub fn moe_group(&self) -> bool {
        self.ops.gemv.moe_group()
    }

    /// Q4-14c: whether launches of more than 8 tokens (prefill) sort the routed slots by expert ([`Gemv::moe_sort`];
    /// `ASTRAL_MOE_SORT`, default on). Only the time changes.
    pub fn moe_sort(&self) -> bool {
        self.ops.gemv.moe_sort()
    }

    /// Q4-14e: whether prefill launches (more than 8 tokens) run the gated-residual mix in token tiles
    /// ([`astral_kernels::qwen4::Qwen4Ops::set_hc_tile`]; `ASTRAL_HC_TILE`, default on). Only the time changes.
    pub fn hc_tile(&self) -> bool {
        self.ops.q4.hc_tile()
    }

    /// Q4-14d: the P1 prefill paths on (`ASTRAL_P1_PREFILL`, default "off"): "dense", "moe" or "all".
    pub fn p1_prefill(&self) -> &'static str {
        match self.ops.gemv.p1_prefill() {
            (false, false) => "off",
            (true, false) => "dense",
            (false, true) => "moe",
            (true, true) => "all",
        }
    }

    /// Q4-18 P1 check: the P1 prefill paths for later launches, `(dense, moe)`. A path can only come back on if it was on
    /// when the session was made (the routed one needs its buffers). Captured graphs are dropped (verify shapes of more
    /// than 8 tokens take the setting).
    pub fn set_p1_prefill(&mut self, dense: bool, moe: bool) -> Result<()> {
        if moe && self.s.p1.is_none() {
            return Err(bad("P1 MoE prefill: the session was made without it".into()));
        }
        self.ops.gemv.set_p1_prefill(dense, moe);
        self.clear_graphs();
        Ok(())
    }

    /// Q4-17b: how the trunk keeps its QSA K / V ("f16" or "fp8").
    pub fn kv_mode(&self) -> &'static str {
        if self.kv8 {
            "fp8"
        } else {
            "f16"
        }
    }

    /// Bytes of device state a speculative step copies (GDN conv tails and recurrences, PLE conv
    /// histories): the snapshot [`Session::verify`] allocates once.
    pub fn snapshot_bytes(&self) -> u64 {
        let gdn: usize = self
            .gdn
            .iter()
            .map(|m| match m {
                MixState::Gdn { conv, ssm } => conv.len() + ssm.len(),
                MixState::Qsa { .. } => 0,
            })
            .sum();
        4 * (gdn + self.ple_conv.iter().map(DeviceBuffer::len).sum::<usize>()) as u64
    }

    /// LQ-F03: the ledger's items for this session ([`memory::session_state`] of its plan and sizes)
    /// next to the bytes its buffers hold, as (name, planned, allocated); equal for every item when
    /// the ledger describes what the session allocates.
    pub fn state_ledger(&self) -> Result<Vec<(&'static str, u64, u64)>> {
        let sp = &self.w.spec;
        let n = memory::StateCounts::of_plan(sp, &self.plan).map_err(bad)?;
        let mut planned = memory::session_state(sp, n, u64::from(self.capacity), self.s.tmax as u64, self.score_bytes, self.snap.is_some(), self.kv8);
        if self.rec.is_some() {
            planned.push(memory::Item { name: "txn_record", bytes: memory::record_bytes(sp, n, self.s.lmax as u64), estimate: false });
        }
        if self.mtp.is_some() {
            planned.push(memory::Item { name: "mtp_state", bytes: memory::mtp_state_bytes(sp, u64::from(self.capacity), self.s.tmax as u64), estimate: false });
        }
        let b = |x: usize| x as u64;
        let mut got: Vec<(&'static str, u64)> = Vec::new();
        let mut add = |name: &'static str, bytes: u64| match got.iter_mut().find(|g| g.0 == name) {
            Some(g) => g.1 += bytes,
            None => got.push((name, bytes)),
        };
        for m in self.gdn.iter().chain(&self.qsa) {
            match m {
                MixState::Gdn { conv, ssm } => {
                    add("gdn_conv_tail", b(conv.bytes()));
                    add("gdn_state", b(ssm.bytes()));
                }
                MixState::Qsa { kv, raw, bkeys } => {
                    add("qsa_kv", b(kv.bytes()));
                    add("indexer_raw_ring", b(raw.bytes()));
                    add("indexer_block_keys", b(bkeys.bytes()));
                }
            }
        }
        add("ple_history", self.ple_conv.iter().map(|c| b(c.bytes())).sum());
        add("indexer_scores", b(self.s.scores.bytes()));
        if self.rec.is_some() {
            add("txn_record", self.record_bytes());
        }
        if let Some(m) = &self.mtp {
            add("mtp_state", m.state_bytes());
        }
        if let Some(sn) = &self.snap {
            add("txn_snapshot", sn.gdn.iter().map(|(c, s)| b(c.bytes() + s.bytes())).sum::<u64>() + sn.ple_conv.iter().map(|c| b(c.bytes())).sum::<u64>());
        }
        let mut rows: Vec<(&'static str, u64, u64)> = planned.iter().map(|i| (i.name, i.bytes, got.iter().find(|g| g.0 == i.name).map_or(0, |g| g.1))).collect();
        rows.extend(got.iter().filter(|g| planned.iter().all(|i| i.name != g.0)).map(|g| (g.0, 0, g.1)));
        Ok(rows)
    }

    /// The committed boundary (tokens consumed for good).
    /// The prefill's launch width (tokens).
    pub fn tmax(&self) -> usize {
        self.s.tmax
    }

    pub fn committed(&self) -> u64 {
        self.txn.committed()
    }

    fn usable(&self) -> Result<()> {
        if self.poisoned {
            return Err(bad("a launch or restore failed part-way; reset() the session".into()));
        }
        Ok(())
    }

    /// A launch outside any speculative step: refused while one is open; the boundary moves with it.
    fn plain(&mut self, tokens: &[u32], nl: usize, trace: Option<&mut Trace>, teacher: Option<&dyn Fn(usize) -> Vec<f32>>, dump: Option<&mut [LayerDump]>) -> Result<()> {
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("a speculative step is open: commit or roll it back first".into()));
        }
        self.launch(tokens, nl, trace, teacher, dump)?;
        if let Err(e) = self.txn.advance(tokens.len() as u64) {
            self.poisoned = true;
            return Err(txn_err(e));
        }
        // The tokens are consumed: a draft that missed them would propose from a wrong context.
        self.poisoned = true;
        self.feed_draft(self.pos - tokens.len() as u32, tokens.len())?;
        self.feed_mtp(self.pos - tokens.len() as u32, tokens)?;
        self.poisoned = false;
        Ok(())
    }

    /// Q4-13: the draft's context takes the last launch's first `rows` tokens, committed at `pos..`.
    fn feed_draft(&mut self, pos: u32, rows: usize) -> Result<()> {
        let f = self.dfeed.first;
        if f >= rows {
            return Ok(());
        }
        if let (Some(d), Some(tp)) = (self.draft.as_mut(), self.taps.as_ref()) {
            d.ingest_rows(&self.ops.gemv, &self.stream, &tp.cat, f, rows - f, pos + f as u32)?;
        }
        Ok(())
    }

    /// Q4-12: opens a speculative step at the committed boundary. `tokens` are the anchor (sampled,
    /// not yet consumed) and its drafts, at most `lmax`. Copies the in-place state, runs the step in
    /// one launch and returns its logits, `[tokens][vocab]`: row `i` predicts the token after
    /// `tokens[i]`, so draft `i + 1` is accepted while it equals row `i`'s choice.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let t = self.verify_launch(tokens)?;
        self.s.logits.to_vec_range(0, t * self.w.spec.vocab as usize)
    }

    /// Q4-14: [`Session::verify`] returning only each row's greedy choice (see [`Session::gpu_greedy`]).
    pub fn verify_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        if !self.gpu_greedy {
            let t = self.verify_launch(tokens)?;
            return self.greedy_rows(t);
        }
        let t = self.verify_launch_with(tokens, true)?;
        Ok(self.pin.choice.as_slice()[..t].iter().map(|&c| c as u32).collect())
    }

    fn verify_launch(&mut self, tokens: &[u32]) -> Result<usize> {
        self.verify_launch_with(tokens, false)
    }

    fn verify_launch_with(&mut self, tokens: &[u32], greedy: bool) -> Result<usize> {
        self.usable()?;
        let t = tokens.len();
        if t == 0 || t > self.s.lmax {
            return Err(bad(format!("verify of {t} tokens: 1..={} (lmax)", self.s.lmax)));
        }
        if self.lazy_on() {
            return self.verify_lazy_with(tokens, greedy);
        }
        self.settle()?;
        let step = self.txn.begin(t as u64 - 1).map_err(txn_err)?;
        if step.start != u64::from(self.pos) {
            self.poisoned = true;
            return Err(bad(format!("boundary {} but position {}", step.start, self.pos)));
        }
        let state_only = self.commit_mode == CommitMode::StateOnly;
        if let Err(e) = self.snapshot().and_then(|()| if state_only { self.record_alloc() } else { Ok(()) }) {
            // The copies only read the live state: drop the step, the session stays usable.
            let _ = self.txn.rollback();
            return Err(e);
        }
        self.pending.clear();
        self.pending.extend_from_slice(tokens);
        if let Some(r) = self.rec.as_mut() {
            r.rows = 0;
        }
        self.recording = state_only;
        let run = self.launch_queued(tokens, t, None, None, None);
        self.recording = false;
        run?;
        if greedy && self.gpu_greedy {
            self.enqueue_greedy_rows(t)?;
        }
        self.finish_launch(t)?;
        if let (true, Some(r)) = (state_only, self.rec.as_mut()) {
            r.rows = t;
        }
        Ok(t)
    }

    /// Keeps a single verify's anchor and its first `accepted` drafts: restores the snapshot and replays
    /// them unless all were accepted. The boundary moves to `start + accepted + 1`.
    /// A merged step stays open for [`Session::commit_share`].
    pub fn commit(&mut self, accepted: usize) -> Result<Commit> {
        self.usable()?;
        let c = single_txn(&mut self.txn, self.pending.len())?.commit(accepted as u64).map_err(txn_err)?;
        let toks = std::mem::take(&mut self.pending);
        let n = (c.committed - c.committed_before) as usize;
        if self.lazy.as_ref().is_some_and(|z| z.open) {
            self.keep_rows(c.committed_before, &toks[..n])?;
        } else if n < toks.len() {
            self.restore(c.committed_before)?;
            match (self.fault, self.commit_mode) {
                (TxnFault::SkipReplay, _) => self.pos = c.committed as u32,
                (_, CommitMode::Replay) => self.launch(&toks[..n], 0, None, None, None)?,
                (_, CommitMode::StateOnly) => self.recompute(&toks[..n], toks.len())?,
            }
        }
        if u64::from(self.pos) != c.committed {
            self.poisoned = true;
            return Err(bad(format!("commit left position {} for boundary {}", self.pos, c.committed)));
        }
        // The last launch (the replay, or the step itself when every draft was accepted or the commit
        // is state-only) holds the kept tokens' taps in its first n rows. A draft that missed them would
        // propose from a wrong context, so a failure here poisons the session.
        self.poisoned = true;
        if self.dlazy {
            self.unfed = Unmade { nth: self.taps_nth, k0: 0, k: n as u32 };
        } else {
            self.feed_draft(c.committed_before as u32, n)?;
        }
        self.feed_mtp(c.committed_before as u32, &toks[..n])?;
        self.poisoned = false;
        Ok(c)
    }

    /// LQ-PW05: allocates the state-only record (once): rows of up to `lmax` tokens per GDN and PLE visit.
    fn record_alloc(&mut self) -> Result<()> {
        if self.rec.is_some() {
            return Ok(());
        }
        let (sp, rows) = (&self.w.spec, self.s.lmax);
        let g = &sp.gdn;
        let qkvz = ((2 * g.key_heads + g.value_heads) * g.key_dim + g.value_heads * g.value_dim) as usize;
        let (vh, sh) = (g.value_heads as usize, (sp.hidden * sp.hc.streams) as usize);
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(&self.ctx, n);
        let gdn = (0..self.gdn.len()).map(|_| Ok((z(rows * qkvz)?, z(rows * 2 * vh)?))).collect::<Result<Vec<_>>>()?;
        let ple = (0..self.ple_conv.len()).map(|_| z(rows * sh)).collect::<Result<Vec<_>>>()?;
        self.rec = Some(Record { gdn, ple, rows: 0 });
        Ok(())
    }

    /// LQ-PW05: after a restore, the in-place state updates of the step's first `toks.len()` tokens from the
    /// verify's record of all `step` rows, in plan order: each PLE visit's conv history, each GDN visit's conv tail
    /// and recurrence (the same kernels on the same rows as a replay), then the PLE token history. The session is
    /// poisoned if this fails part-way.
    fn recompute(&mut self, toks: &[u32], step: usize) -> Result<()> {
        let Session { w, stream, ops, plan, gdn, ple_conv, ple_history, s, rec, fault, lw, pass, pos, poisoned, .. } = self;
        let rec = rec.as_ref().ok_or_else(|| bad("state-only commit without a record".into()))?;
        if rec.rows != step {
            return Err(bad(format!("state-only commit of a {step}-row step, but {} rows recorded", rec.rows)));
        }
        let n = if *fault == TxnFault::StateOverrun { toks.len() + 1 } else { toks.len() };
        let sp = &w.spec;
        let g = &sp.gdn;
        let shape = GdnShape { k_heads: g.key_heads, v_heads: g.value_heads, head_dim: g.key_dim };
        let (qkvw, vh) = (shape.qkv_width() as usize, g.value_heads as usize);
        let row = qkvw + (g.value_heads * g.value_dim) as usize;
        let (sh, nt) = (sp.hidden * sp.hc.streams, n as u32);
        *poisoned = true;
        let (mut gi, mut pi) = (0usize, 0usize);
        for (li, v) in plan.visits.iter().enumerate() {
            let layer = &w.layers[v.weight_layer as usize];
            if v.ple_inject {
                ops.q4.ple_conv_state(stream, &rec.ple[pi], &mut ple_conv[pi], sh, sp.ple.conv_kernel, sp.ple.dilation, nt)?;
                pi += 1;
            }
            if v.kind != LayerKind::Gdn {
                continue;
            }
            // The slot the launch used (LQ-R02's `Shared` fault maps an extra pass onto its trunk visit's).
            let slot = match lw.as_ref() {
                Some(l) if l.fault == LoopFault::Shared && pass[li] > 0 => plan.visits.iter().find(|u| u.weight_layer == v.weight_layer).map_or(v.state_slot, |u| u.state_slot),
                _ => v.state_slot,
            } as usize;
            let (Mixer::Gdn { conv, neg_a, dt_bias, .. }, MixState::Gdn { conv: cst, ssm }) = (&layer.mixer, &mut gdn[slot]) else {
                return Err(bad(format!("visit {li}: a GDN visit without GDN weights and state")));
            };
            let (q, ab) = &rec.gdn[gi];
            gi += 1;
            ops.qw.conv_silu(stream, q, row, &mut s.qkvc, nt, cst, conv, qkvw as u32)?;
            let (a, b) = (ab.view(0, ab.len())?, ab.view(vh, ab.len() - vh)?);
            ops.qw.gdn(stream, shape, &mut s.qkvc, &b, &a, 2 * vh, neg_a, dt_bias, &mut s.beta, &mut s.g, ssm, &mut s.core, nt)?;
        }
        if *fault != TxnFault::SkipPleHistory
            && let Some(p) = w.layers.iter().find_map(|l| l.ple.as_ref())
        {
            let t: Vec<i64> = toks.iter().map(|&x| i64::from(x)).collect();
            p.hash.ids(ple_history, &t);
        }
        stream.synchronize()?;
        *pos += toks.len() as u32;
        *poisoned = false;
        Ok(())
    }

    /// Drops a single verify's step: the state returns to the snapshot, the boundary stays.
    /// A merged step stays open for [`Session::commit_share`].
    pub fn rollback(&mut self) -> Result<()> {
        self.usable()?;
        let s = single_txn(&mut self.txn, self.pending.len())?.rollback().map_err(txn_err)?;
        self.pending.clear();
        if self.lazy.as_ref().is_some_and(|z| z.open) {
            return self.keep_rows(s.start, &[]);
        }
        self.restore(s.start)
    }

    /// One token; returns the logits after it.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.plain(&[token], 1, None, None, None)?;
        self.s.logits.to_vec_range(0, self.w.spec.vocab as usize)
    }

    /// Q4-14: [`Session::prefill`] returning the greedy choice after the prompt.
    pub fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32> {
        self.prefill_chunks(tokens, &[], |_| false, |_, _| Ok(()))?;
        Ok(self.greedy_rows(1)?[0])
    }

    /// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): [`Session::step`] leaving the logits on the device ([`Session::cand_rows`] or
    /// [`Session::logits_row`] read them).
    pub fn step_launch(&mut self, token: u32) -> Result<()> {
        self.plain(&[token], 1, None, None, None)
    }

    /// Q4-21 (ASTRAL_Q4_SPEC_SAMPLE): [`Session::verify`] leaving its logits rows on the device; returns how many.
    pub fn verify_rows(&mut self, tokens: &[u32]) -> Result<usize> {
        self.verify_launch(tokens)
    }

    /// Q4-21: row `r` of the last launch's logits.
    pub fn logits_row(&self, r: usize) -> Result<Vec<f32>> {
        let v = self.w.spec.vocab as usize;
        self.s.logits.to_vec_range(r * v, v)
    }

    /// Q4-14: [`Session::step`] returning the greedy choice after the token.
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        if !self.gpu_greedy {
            self.plain(&[token], 1, None, None, None)?;
            return Ok(self.greedy_rows(1)?[0]);
        }
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("a speculative step is open: commit or roll it back first".into()));
        }
        self.launch_queued(&[token], 1, None, None, None)?;
        self.enqueue_greedy_rows(1)?;
        self.finish_launch(1)?;
        let choice = self.pin.choice.as_slice()[0] as u32;
        if let Err(e) = self.txn.advance(1) {
            self.poisoned = true;
            return Err(txn_err(e));
        }
        // The token is consumed: a draft that missed it would propose from a wrong context.
        self.poisoned = true;
        self.feed_draft(self.pos - 1, 1)?;
        self.feed_mtp(self.pos - 1, &[token])?;
        self.poisoned = false;
        Ok(choice)
    }

    /// Enqueues GPU argmax and async pinned readback of the first `rows` choices on `self.stream`.
    fn enqueue_greedy_rows(&mut self, rows: usize) -> Result<()> {
        let v = self.w.spec.vocab as usize;
        self.ops.q4.argmax_rows_mb(&self.stream, &self.s.logits, v as u32, v, &mut self.s.choice_part, &mut self.s.choice, rows as u32)?;
        self.s.choice.copy_range_to_pinned_async(0, rows, &mut self.pin.choice, 0, &self.stream)
    }

    /// The greedy choices of the last launch's first `rows` logits rows: on the GPU, only the choices copied
    /// back; otherwise the host picks from the copied rows. Both take the first largest.
    fn greedy_rows(&mut self, rows: usize) -> Result<Vec<u32>> {
        let v = self.w.spec.vocab as usize;
        if !self.gpu_greedy {
            let l = self.s.logits.to_vec_range(0, rows * v)?;
            return Ok(l.chunks(v).map(first_max).collect());
        }
        self.enqueue_greedy_rows(rows)?;
        self.stream.synchronize()?;
        Ok(self.pin.choice.as_slice()[..rows].iter().map(|&c| c as u32).collect())
    }

    /// The prompt in launches of `tmax` from the current position, capturing the listed layers (no logits).
    pub fn dump(&mut self, tokens: &[u32], layers: &[usize]) -> Result<Vec<LayerDump>> {
        self.dump_with(tokens, layers, false)
    }

    /// Q4-17: [`Self::dump`] keeping only the QSA layers' kept blocks (no streams: a 128K prompt's
    /// streams would not fit in host memory).
    pub fn dump_kept(&mut self, tokens: &[u32], layers: &[usize]) -> Result<Vec<LayerDump>> {
        self.dump_with(tokens, layers, true)
    }

    fn dump_with(&mut self, tokens: &[u32], layers: &[usize], kept_only: bool) -> Result<Vec<LayerDump>> {
        if let Some(l) = layers.iter().find(|&&l| l >= self.plan.visits.len()) {
            return Err(bad(format!("dump: visit {l} of {}", self.plan.visits.len())));
        }
        if self.taps.is_some() {
            return Err(bad("dump: a draft is attached (its taps would miss the dumped visits)".into()));
        }
        let mut d: Vec<LayerDump> = layers.iter().map(|&layer| LayerDump { layer, kept_only, ..Default::default() }).collect();
        for chunk in tokens.chunks(self.s.tmax) {
            self.plain(chunk, 0, None, None, Some(&mut d))?;
        }
        Ok(d)
    }

    /// Scoring from the current position: runs `ids[..ids.len() - 1]` in launches of `tmax` and calls
    /// `f(k, logits)` with the logits that predict `ids[k]`, for every `k` in `first..ids.len()`,
    /// in order. Needs `lmax == tmax` for full launches of scored positions.
    pub fn score(&mut self, ids: &[u32], first: usize, mut f: impl FnMut(usize, &[f32]) -> Result<()>) -> Result<()> {
        if first == 0 || first >= ids.len() {
            return Err(bad(format!("score: first {first} of {} ids", ids.len())));
        }
        let v = self.w.spec.vocab as usize;
        let body = &ids[..ids.len() - 1];
        let mut a = 0;
        while a < body.len() {
            let b = (a + self.s.tmax).min(body.len());
            let nl = b.saturating_sub(a.max(first - 1));
            if nl > self.s.lmax {
                return Err(bad(format!("score: {nl} scored positions in one launch, lmax {}", self.s.lmax)));
            }
            self.plain(&body[a..b], nl, None, None, None)?;
            if nl > 0 {
                let l = self.s.logits.to_vec_range(0, nl * v)?;
                for (i, row) in l.chunks(v).enumerate() {
                    f(b - nl + i + 1, row)?;
                }
            }
            a = b;
        }
        Ok(())
    }

    /// A whole prompt in one launch from the current position, with every position's logits and
    /// every layer's output; `teacher(layer)` (layers >= 1) replaces that layer's input streams.
    pub fn trace(&mut self, tokens: &[u32], teacher: Option<&dyn Fn(usize) -> Vec<f32>>) -> Result<Trace> {
        let mut tr = Trace::default();
        self.plain(tokens, tokens.len(), Some(&mut tr), teacher, None)?;
        tr.logits = self.s.logits.to_vec_range(0, tokens.len() * self.w.spec.vocab as usize)?;
        Ok(tr)
    }
}

#[cfg(test)]
mod tests;
