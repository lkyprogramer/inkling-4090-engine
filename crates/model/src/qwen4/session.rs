// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Qwen4-35B-A3B on the GPU (Q4-08), numerics profile P0 / `Q4-W4A16-REF`, eager launches.
//!
//! Weights come from the ModelOpt NVFP4 release: the routed experts stay NVFP4 (one copy, no
//! prefill fragment planes, `weight_scale_2` as the per-expert matrix scale; gate and up share it,
//! checked on load), every other matrix stays BF16; the embedding table and the FP8 PLE table stay
//! in host memory and are read by rows. Every GEMV takes f32 activations and accumulates in f32,
//! and the QSA K/V cache holds f16 (the indexer's raw and block keys stay f32; the raw keys live in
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
//! A DFlash2 draft (Q4-13, [`Session::attach_draft`]) makes every launch copy the draft's taps (the
//! attention inputs of the visits [`TapStyle::NextAttnInput`] names) on the stream, and every
//! committed token (a plain launch, or a step's kept tokens at [`Session::commit`]) enter the draft's
//! context; [`Session::propose`] runs the draft at the committed boundary.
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
use astral_kernels::qwen::{gdn_scratch, GdnShape, QwenOps};
use astral_kernels::qwen4::{sparse_max_splits, sparse_workspace, AheadSpan, AheadSpans, NormGate, Qwen4Ops, AHEAD_SPANS};
use astral_kernels::qwen4_rows::{rows_table, AttnShape, DraftRow, GdnPrep, GdnRows, IdxShape, Kv8, Qwen4Rows, Seg, StateOff, IDX_SOLO, ROWS_MAX, SEGS_MAX, TABLE_WORDS};
use astral_kernels::KernelRegistry;
use astral_kvcache::{Commit, StateTxn, TxnError};
use astral_loader::safetensors_set::{SafetensorsSet, TensorLoc};
use astral_loader::Gguf;
use astral_quant::{modelopt_nvfp4_to_planes, modelopt_nvfp4_to_planes_into};
use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("qwen4 session: {m}"))
}

fn to_f32(dtype: &str, b: &[u8], name: &str) -> Result<Vec<f32>> {
    Ok(match dtype {
        "BF16" => b.as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)).collect(),
        "F32" => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        d => return Err(bad(format!("{name}: dtype {d}, expected BF16 or F32"))),
    })
}

struct Load<'a> {
    set: &'a SafetensorsSet,
    ctx: &'a Arc<Context>,
    bytes: usize,
    /// Q4-17a: [`Load::dense`] converts to Q8_0 (`ASTRAL_Q4_DENSE=q8`), except the groups in `dense_keep`.
    dense_q8: bool,
    /// Q4-21 (`ASTRAL_Q4_DENSE=q8b`, P1): with `dense_q8`, one Q8_0 scale per 128 values of k ([`bf16_rows_q8_0_b128`]).
    dense_b128: bool,
    dense_keep: Vec<String>,
    /// L4 (v3.0.435, `ASTRAL_Q4_DENSE_LOW=g1,g2`, B class): with `dense_q8`, these groups' Q8_0 values are limited to
    /// ±`dense_low_max` (`ASTRAL_Q4_DENSE_LOW_MAX`, default 31: six bits) ([`bf16_rows_q8_0_max`]).
    dense_low: Vec<String>,
    dense_low_max: u8,
    /// L4 (v3.0.435, `ASTRAL_Q4_DENSE_Q6=1`): the `dense_low` groups (max ≤ 31) held packed in six bits ([`GemvMatrix::upload_q6`]).
    dense_q6: bool,
    /// The largest six-bit matrix's n k (0 without one): [`Weights::q6_max`].
    q6_max: usize,
    /// Q4-17Q H-S: routed experts from this GGUF's `blk.L.ffn_{gate,up,down}_exps` (`ASTRAL_Q4_EXPERTS_GGUF`).
    experts_gguf: Option<Gguf>,
    /// C1: the trunk's HC mixers' down / inject stacks in Q8_0 (`ASTRAL_Q4_HC_Q8=1`, a numeric change).
    hc_q8: bool,
    /// Q4-21 (`ASTRAL_Q4_OVERLAY=<dir>`; Swift): tensors read from this set instead of the checkpoint (same names, dtypes and
    /// shapes), and the names read from it so far.
    overlay: Option<&'a SafetensorsSet>,
    overlaid: std::sync::Mutex<std::collections::BTreeSet<String>>,
}

/// Q4-17a / Q4-17d: BF16 rows of `k` values (`k` a multiple of 32) appended to `blocks` as Q8_0 blocks, each row
/// quantised from its exact BF16 values in blocks of 32 as ggml's `quantize_row_q8_0_ref`
/// (`astral_quant::quantize_q8_0_into`: `d = amax / 127`, round to nearest, `d` stored as f16).
pub(crate) fn bf16_rows_q8_0(b: &[u8], k: usize, blocks: &mut Vec<u8>) -> Result<()> {
    if k == 0 || !k.is_multiple_of(32) || !b.len().is_multiple_of(2 * k) {
        return Err(bad(format!("Q8_0 rows: {} bytes are not BF16 rows of {k} values (a multiple of 32)", b.len())));
    }
    let per_row = k / 32 * 34;
    let start = blocks.len();
    blocks.resize(start + b.len() / (2 * k) * per_row, 0u8);
    let mut row = Vec::with_capacity(k);
    for (r, src) in b.chunks_exact(2 * k).enumerate() {
        row.clear();
        row.extend(src.as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)));
        let o = start + r * per_row;
        astral_quant::quantize_q8_0_into(&row, &mut blocks[o..o + per_row])?;
    }
    Ok(())
}

/// L4 (v3.0.435, `ASTRAL_Q4_DENSE_LOW`): [`bf16_rows_q8_0`] with the values limited to ±`max` (1..=127): per block of 32,
/// `d = amax / max`, values rounded to nearest (and clamped to ±`max`), `d` stored as f16. `max` 127 is [`bf16_rows_q8_0`]'s
/// rule; 31 and 15 give the values of a six- and a five-bit format in the Q8_0 layout, so the kernels are unchanged.
pub(crate) fn bf16_rows_q8_0_max(b: &[u8], k: usize, max: u8, blocks: &mut Vec<u8>) -> Result<()> {
    if k == 0 || !k.is_multiple_of(32) || !b.len().is_multiple_of(2 * k) || !(1..=127).contains(&max) {
        return Err(bad(format!("Q8_0 rows (max {max}): {} bytes are not BF16 rows of {k} values (a multiple of 32)", b.len())));
    }
    let start = blocks.len();
    blocks.resize(start + b.len() / (2 * k) * (k / 32 * 34), 0u8);
    let m = f32::from(max);
    for (bi, (out, src)) in blocks[start..].as_chunks_mut::<34>().0.iter_mut().zip(b.as_chunks::<64>().0).enumerate() {
        let mut g = [0f32; 32];
        for (v, c) in g.iter_mut().zip(src.as_chunks::<2>().0) {
            *v = f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16);
        }
        let mut amax = 0f32;
        for &v in &g {
            if !v.is_finite() {
                return Err(bad(format!("Q8_0 rows (max {max}): non-finite input in block {bi}")));
            }
            amax = amax.max(v.abs());
        }
        let d = amax / m;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = astral_quant::f32_to_f16(d);
        if dh == 0x7c00 || !id.is_finite() {
            return Err(bad(format!("Q8_0 rows (max {max}): non-finite scale or inverse at block {bi}")));
        }
        out[..2].copy_from_slice(&dh.to_le_bytes());
        for (byte, &v) in out[2..].iter_mut().zip(&g) {
            *byte = ((v * id).round().clamp(-m, m) as i8) as u8;
        }
    }
    Ok(())
}

/// Q4-21 (`ASTRAL_Q4_DENSE=q8b`): [`bf16_rows_q8_0`] with one scale per 128 values (`k % 128 == 0`): `d = amax / 127` over the
/// 128, values rounded to nearest as in `astral_quant::quantize_q8_0_into`, and `d` (as f16) stored in all four of their blocks.
pub(crate) fn bf16_rows_q8_0_b128(b: &[u8], k: usize, blocks: &mut Vec<u8>) -> Result<()> {
    if k == 0 || !k.is_multiple_of(128) || !b.len().is_multiple_of(2 * k) {
        return Err(bad(format!("Q8_0 b128 rows: {} bytes are not BF16 rows of {k} values (a multiple of 128)", b.len())));
    }
    let start = blocks.len();
    blocks.resize(start + b.len() / (2 * k) * (k / 32 * 34), 0u8);
    let mut g = [0f32; 128];
    for (gi, (out, src)) in blocks[start..].as_chunks_mut::<{ 4 * 34 }>().0.iter_mut().zip(b.as_chunks::<{ 2 * 128 }>().0).enumerate() {
        for (v, c) in g.iter_mut().zip(src.as_chunks::<2>().0) {
            *v = f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16);
        }
        let mut amax = 0f32;
        for &v in &g {
            if !v.is_finite() {
                return Err(bad(format!("Q8_0 b128: non-finite input in group {gi}")));
            }
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = astral_quant::f32_to_f16(d);
        for (blk, vs) in out.as_chunks_mut::<34>().0.iter_mut().zip(g.as_chunks::<32>().0) {
            blk[..2].copy_from_slice(&dh.to_le_bytes());
            for (byte, &v) in blk[2..].iter_mut().zip(vs) {
                *byte = ((v * id).round() as i8) as u8;
            }
        }
    }
    Ok(())
}

/// L1 (v3.0.422 / v3.0.428): the token ids of `ASTRAL_Q4_DRAFT_VOCAB` (a file of whitespace-separated ids), if set.
fn draft_vocab_ids() -> Result<Option<Vec<u32>>> {
    let Some(p) = std::env::var_os("ASTRAL_Q4_DRAFT_VOCAB") else { return Ok(None) };
    let txt = std::fs::read_to_string(&p).map_err(|e| bad(format!("ASTRAL_Q4_DRAFT_VOCAB {}: {e}", p.to_string_lossy())))?;
    txt.split_ascii_whitespace().map(|w| w.parse::<u32>().map_err(|_| bad(format!("ASTRAL_Q4_DRAFT_VOCAB: token id {w}")))).collect::<Result<Vec<u32>>>().map(Some)
}

/// L1 (v3.0.427 / v3.0.428, `ASTRAL_Q4_HEAD`): the LM head's format.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadKind {
    /// As the dense trunk matrices (`ASTRAL_Q4_DENSE`).
    Dense,
    /// Every row NVFP4 on tensor cores (B class).
    Nvfp4,
    /// The `ASTRAL_Q4_DRAFT_VOCAB` rows as the Q8_0 head's, every other row NVFP4 on tensor cores (B class).
    Hybrid,
}

impl Load<'_> {
    fn full(name: &str) -> String {
        if name == "lm_head.weight" || name.starts_with("mtp.") {
            name.to_string()
        } else {
            format!("{PREFIX}{name}")
        }
    }

    fn read(&self, name: &str) -> Result<(String, Vec<u64>, Vec<u8>)> {
        let full = Self::full(name);
        let t = self.set.tensor(&full).ok_or_else(|| bad(format!("missing tensor {full}")))?;
        if let Some(o) = self.overlay
            && let Some(v) = o.tensor(&full)
        {
            if v.dtype != t.dtype || v.shape != t.shape {
                return Err(bad(format!("overlay {full}: {} {:?} where the checkpoint has {} {:?}", v.dtype, v.shape, t.dtype, t.shape)));
            }
            self.overlaid.lock().map_err(|_| bad("overlay lock".into()))?.insert(full.clone());
            return Ok((v.dtype.clone(), v.shape.clone(), o.read(&full, 4 << 30)?));
        }
        let (dtype, shape) = (t.dtype.clone(), t.shape.clone());
        Ok((dtype, shape, self.set.read(&full, 4 << 30)?))
    }

    fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        let (dtype, _, b) = self.read(name)?;
        to_f32(&dtype, &b, name)
    }

    /// A vector on the device; `plus_one`: an RMSNorm weight of the model's `1 + w` form.
    fn vec(&mut self, name: &str, plus_one: bool) -> Result<DeviceBuffer<f32>> {
        let mut v = self.f32s(name)?;
        if plus_one {
            v.iter_mut().for_each(|x| *x += 1.0);
        }
        self.bytes += v.len() * 4;
        DeviceBuffer::from_slice(self.ctx, &v)
    }

    /// A BF16 tensor's raw values on the device.
    fn bf16(&mut self, name: &str) -> Result<DeviceBuffer<u16>> {
        let (dtype, _, b) = self.read(name)?;
        if dtype != "BF16" {
            return Err(bad(format!("{name}: dtype {dtype}, expected BF16")));
        }
        let v: Vec<u16> = b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        self.bytes += b.len();
        DeviceBuffer::from_slice(self.ctx, &v)
    }

    /// BF16 matrices with the same columns stacked by rows into one GEMV matrix.
    fn mat(&mut self, names: &[String]) -> Result<GemvMatrix> {
        let (mut raw, mut n, mut k) = (Vec::new(), 0u64, 0u64);
        for name in names {
            let (dtype, shape, b) = self.read(name)?;
            let [rows, cols] = shape.as_slice() else { return Err(bad(format!("{name}: shape {shape:?}"))) };
            if dtype != "BF16" || (k != 0 && k != *cols) {
                return Err(bad(format!("{name}: {dtype} {shape:?} (expected BF16 with {k} columns)")));
            }
            k = *cols;
            n += rows;
            raw.extend_from_slice(&b);
        }
        let m = GemvMatrix::upload(self.ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], None)?;
        self.bytes += m.bytes();
        Ok(m)
    }

    /// Q4-17a: [`Self::mat`] for a dense trunk matrix; with `ASTRAL_Q4_DENSE=q8` the same stack in Q8_0, each row
    /// quantised from its exact BF16 values in blocks of 32 as ggml's `quantize_row_q8_0_ref`
    /// (`astral_quant::quantize_q8_0_into`: `d = amax / 127`, round to nearest, `d` stored as f16).
    /// `group` (`lm_head`, `gdn`, `qsa`, `shared`, `ple`) stays BF16 when `ASTRAL_Q4_DENSE_KEEP` lists it (ablations).
    fn dense(&mut self, group: &str, names: &[String]) -> Result<GemvMatrix> {
        if !self.dense_q8 || self.dense_keep.iter().any(|g| g == group) {
            return self.mat(names);
        }
        if self.dense_low.iter().any(|g| g == group) {
            return self.q8_max(names, self.dense_low_max);
        }
        self.q8(names)
    }

    /// L4 (v3.0.435): [`Self::q8`] with the values limited to ±`max` ([`bf16_rows_q8_0_max`]; `ASTRAL_Q4_DENSE_LOW`).
    fn q8_max(&mut self, names: &[String], max: u8) -> Result<GemvMatrix> {
        let (mut blocks, mut n, mut k) = (Vec::new(), 0u64, 0u64);
        for name in names {
            let (dtype, shape, b) = self.read(name)?;
            let [rows, cols] = shape.as_slice() else { return Err(bad(format!("{name}: shape {shape:?}"))) };
            if dtype != "BF16" || (k != 0 && k != *cols) || !cols.is_multiple_of(32) || b.len() as u64 != rows * cols * 2 {
                return Err(bad(format!("{name}: {dtype} {shape:?}, {} bytes (expected BF16 with {k} columns, a multiple of 32)", b.len())));
            }
            k = *cols;
            n += rows;
            bf16_rows_q8_0_max(&b, k as usize, max, &mut blocks)?;
        }
        let (qs, sc) = astral_quant::repack_q8_0(&blocks)?;
        let m = if self.dense_q6 {
            let packed = astral_quant::pack_q6_rows(&qs, n as usize, k as usize)?;
            self.q6_max = self.q6_max.max(n as usize * k as usize);
            GemvMatrix::upload_q6(self.ctx, n as u32, k as u32, &packed, &sc)?
        } else {
            GemvMatrix::upload(self.ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &sc, None)?
        };
        self.bytes += m.bytes();
        Ok(m)
    }

    /// L1 (v3.0.427, `ASTRAL_Q4_HEAD=nvfp4`, B class): the BF16 matrix `name` quantised to NVFP4 at load
    /// ([`astral_quant::quantize_bf16_nvfp4`]) and uploaded as tensor-core tiles ([`GemvMatrix::upload_head_tc`]).
    fn head_nvfp4(&mut self, name: &str) -> Result<GemvMatrix> {
        let (dtype, shape, b) = self.read(name)?;
        let [rows, cols] = shape.as_slice() else { return Err(bad(format!("{name}: shape {shape:?}"))) };
        if dtype != "BF16" || !cols.is_multiple_of(64) || b.len() as u64 != rows * cols * 2 {
            return Err(bad(format!("{name}: {dtype} {shape:?}, {} bytes (expected BF16 with a multiple of 64 columns)", b.len())));
        }
        let (n, k) = (*rows as usize, *cols as usize);
        let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16);
        let p = astral_quant::quantize_bf16_nvfp4(&b, n, k, threads)?;
        let m = GemvMatrix::upload_head_tc(self.ctx, n as u32, k as u32, &p.qs, &p.aux, p.mat_scale)?;
        self.bytes += m.bytes();
        Ok(m)
    }

    /// L1 (v3.0.428, `ASTRAL_Q4_HEAD=hybrid`, B class): the BF16 matrix `name` split by rows: the rows `ids` in Q8_0, quantised as
    /// [`Self::q8`] quantises them (the same bits as those rows of the Q8_0 head), every other row NVFP4 as [`Self::head_nvfp4`]
    /// (its matrix factor from those rows' largest value), as one [`GemvMatrix::upload_head_split`] matrix.
    fn head_hybrid(&mut self, name: &str, ids: &[u32]) -> Result<GemvMatrix> {
        let (dtype, shape, b) = self.read(name)?;
        let [rows, cols] = shape.as_slice() else { return Err(bad(format!("{name}: shape {shape:?}"))) };
        let (n, k) = (*rows as usize, *cols as usize);
        if dtype != "BF16" || !k.is_multiple_of(64) || b.len() != n * k * 2 {
            return Err(bad(format!("{name}: {dtype} {shape:?}, {} bytes (expected BF16 with a multiple of 64 columns)", b.len())));
        }
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() || ids.len() >= n || ids.last().is_some_and(|&t| t as usize >= n) {
            return Err(bad(format!("{name}: {} Q8_0 rows (largest {:?}) of {n}", ids.len(), ids.last())));
        }
        let mut in_q8 = vec![false; n];
        for &t in &ids {
            in_q8[t as usize] = true;
        }
        let rest: Vec<u32> = (0..n as u32).filter(|&t| !in_q8[t as usize]).collect();
        let gather = |set: &[u32]| -> Vec<u8> { set.iter().flat_map(|&t| b[t as usize * k * 2..(t as usize + 1) * k * 2].iter().copied()).collect() };
        let (ba, bb) = (gather(&ids), gather(&rest));
        drop(b);
        let b128 = self.dense_b128 && k.is_multiple_of(128);
        let mut blocks = Vec::new();
        if b128 {
            bf16_rows_q8_0_b128(&ba, k, &mut blocks)?;
        } else {
            bf16_rows_q8_0(&ba, k, &mut blocks)?;
        }
        let (qs, sc) = astral_quant::repack_q8_0(&blocks)?;
        let mut q8 = GemvMatrix::upload(self.ctx, GemvType::Q8_0, ids.len() as u32, k as u32, 1, &qs, &sc, None)?;
        q8.b128 = b128;
        let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16);
        let p = astral_quant::quantize_bf16_nvfp4(&bb, rest.len(), k, threads)?;
        let nv = GemvMatrix::upload_head_tc(self.ctx, rest.len() as u32, k as u32, &p.qs, &p.aux, p.mat_scale)?;
        let m = GemvMatrix::upload_head_split(self.ctx, n as u32, q8, nv, ids)?;
        self.bytes += m.bytes();
        Ok(m)
    }

    /// The BF16 stack `names` as one Q8_0 matrix (see [`Self::dense`]).
    fn q8(&mut self, names: &[String]) -> Result<GemvMatrix> {
        let (mut blocks, mut n, mut k) = (Vec::new(), 0u64, 0u64);
        for name in names {
            let (dtype, shape, b) = self.read(name)?;
            let [rows, cols] = shape.as_slice() else { return Err(bad(format!("{name}: shape {shape:?}"))) };
            if dtype != "BF16" || (k != 0 && k != *cols) || !cols.is_multiple_of(32) || b.len() as u64 != rows * cols * 2 {
                return Err(bad(format!("{name}: {dtype} {shape:?}, {} bytes (expected BF16 with {k} columns, a multiple of 32)", b.len())));
            }
            k = *cols;
            n += rows;
            if self.dense_b128 && k.is_multiple_of(128) {
                bf16_rows_q8_0_b128(&b, k as usize, &mut blocks)?;
            } else {
                bf16_rows_q8_0(&b, k as usize, &mut blocks)?;
            }
        }
        let (qs, sc) = astral_quant::repack_q8_0(&blocks)?;
        let mut m = GemvMatrix::upload(self.ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &sc, None)?;
        m.b128 = self.dense_b128 && k.is_multiple_of(128);
        self.bytes += m.bytes();
        Ok(m)
    }

    /// The routed experts of one layer as two NVFP4 stacks: `gate_up` (`[gate inter | up inter][hidden]`
    /// per expert) and `down` (`[hidden][inter]`), each expert's `weight_scale_2` its matrix scale.
    fn experts(&mut self, base: &str, experts: usize, inter: usize, hidden: usize) -> Result<(GemvMatrix, GemvMatrix)> {
        let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16);
        let p = load_experts_planes(self.set, self.overlay, &self.overlaid, base, experts, inter, hidden, threads)?;
        let gate_up = GemvMatrix::upload(self.ctx, GemvType::Nvfp4, 2 * inter as u32, hidden as u32, experts as u32, &p.gq, &p.ga, Some(&p.gs))?;
        let down = GemvMatrix::upload(self.ctx, GemvType::Nvfp4, hidden as u32, inter as u32, experts as u32, &p.dq, &p.da, Some(&p.ds))?;
        self.bytes += gate_up.bytes() + down.bytes() + 8 * experts;
        Ok((gate_up, down))
    }

    /// Q4-17Q H-S: the routed experts of layer `li` from the GGUF's raw IQ blocks (no requantisation): `gate_up`
    /// stacks each expert's gate rows then its up rows (one type, as llama.cpp's quantiser keeps them), `down` is the
    /// tensor as stored; no matrix scale (the blocks hold absolute values). Experts keep the checkpoint's order.
    fn experts_iq(&mut self, li: usize, experts: usize, inter: usize, hidden: usize) -> Result<(GemvMatrix, GemvMatrix)> {
        let g = self.experts_gguf.as_ref().ok_or_else(|| bad("no experts GGUF".into()))?;
        let t = |n: &str, dims: [usize; 3]| -> Result<(astral_loader::TensorInfo, GemvType)> {
            let name = format!("blk.{li}.ffn_{n}_exps.weight");
            let ti = g.tensor(&name).ok_or_else(|| bad(format!("experts GGUF: no {name}")))?;
            let ty = GemvType::from_iq(ti.ty).ok_or_else(|| bad(format!("{name}: {:?} is not an IQ type", ti.ty)))?;
            if ti.dims.iter().map(|&d| d as usize).ne(dims) {
                return Err(bad(format!("{name}: dims {:?}, expected {dims:?}", ti.dims)));
            }
            Ok((ti.clone(), ty))
        };
        let (gt, gty) = t("gate", [hidden, inter, experts])?;
        let (ut, uty) = t("up", [hidden, inter, experts])?;
        let (dt, dty) = t("down", [inter, hidden, experts])?;
        if gty != uty {
            return Err(bad(format!("layer {li}: gate {gty:?} and up {uty:?} differ")));
        }
        let pe = inter * gty.row_bytes(hidden as u32).0;
        let (gb, ub) = (g.read_tensor(&gt)?, g.read_tensor(&ut)?);
        if gb.len() != experts * pe || ub.len() != experts * pe {
            return Err(bad(format!("layer {li}: gate / up {} / {} bytes, expected {}", gb.len(), ub.len(), experts * pe)));
        }
        let mut gq = Vec::with_capacity(2 * experts * pe);
        for e in 0..experts {
            gq.extend_from_slice(&gb[e * pe..(e + 1) * pe]);
            gq.extend_from_slice(&ub[e * pe..(e + 1) * pe]);
        }
        let dq = g.read_tensor(&dt)?;
        let gate_up = GemvMatrix::upload(self.ctx, gty, 2 * inter as u32, hidden as u32, experts as u32, &gq, &[], None)?;
        let down = GemvMatrix::upload(self.ctx, dty, hidden as u32, inter as u32, experts as u32, &dq, &[], None)?;
        self.bytes += gate_up.bytes() + down.bytes();
        Ok((gate_up, down))
    }
}

struct ExpertPlanes {
    gq: Vec<u8>,
    ga: Vec<u8>,
    gs: Vec<f32>,
    dq: Vec<u8>,
    da: Vec<u8>,
    ds: Vec<f32>,
}

const MAX_EXPERT_TENSOR_BYTES: u64 = 4 << 30;

fn locate_with_overlay<'a>(set: &'a SafetensorsSet, overlay: Option<&'a SafetensorsSet>, overlaid: &mut Vec<String>, name: &str) -> Result<(&'a SafetensorsSet, TensorLoc)> {
    let full = Load::full(name);
    let base_loc = set.locate(&full).ok_or_else(|| bad(format!("missing tensor {full}")))?;
    if let Some(o) = overlay
        && let Some(ov_loc) = o.locate(&full)
    {
        let (vt, bt) = (ov_loc.tensor(), base_loc.tensor());
        if vt.dtype != bt.dtype || vt.shape != bt.shape {
            return Err(bad(format!("overlay {full}: {} {:?} where the checkpoint has {} {:?}", vt.dtype, vt.shape, bt.dtype, bt.shape)));
        }
        overlaid.push(full);
        return Ok((o, ov_loc));
    }
    Ok((set, base_loc))
}

fn read_located_into(set: &SafetensorsSet, overlay: Option<&SafetensorsSet>, overlaid: &mut Vec<String>, name: &str, buf: &mut Vec<u8>) -> Result<()> {
    let (src, loc) = locate_with_overlay(set, overlay, overlaid, name)?;
    let len = loc.tensor().len;
    if len > MAX_EXPERT_TENSOR_BYTES {
        return Err(AstralError::Invalid(format!("safetensors set: {}: {len} bytes exceeds the {MAX_EXPERT_TENSOR_BYTES}-byte limit", loc.tensor().name)));
    }
    buf.resize(len as usize, 0);
    src.read_located(&loc, 0, buf)
}

fn read_located_f32(set: &SafetensorsSet, overlay: Option<&SafetensorsSet>, overlaid: &mut Vec<String>, name: &str) -> Result<f32> {
    let (src, loc) = locate_with_overlay(set, overlay, overlaid, name)?;
    let len = loc.tensor().len;
    if len != 4 {
        return Err(bad(format!("{name}: {len} bytes")));
    }
    let mut b = [0u8; 4];
    src.read_located(&loc, 0, &mut b)?;
    Ok(f32::from_le_bytes(b))
}

#[allow(clippy::too_many_arguments)]
fn load_experts_planes(
    set: &SafetensorsSet,
    overlay: Option<&SafetensorsSet>,
    overlaid: &std::sync::Mutex<std::collections::BTreeSet<String>>,
    base: &str,
    experts: usize,
    inter: usize,
    hidden: usize,
    threads: usize,
) -> Result<ExpertPlanes> {
    if experts == 0 {
        return Ok(ExpertPlanes { gq: Vec::new(), ga: Vec::new(), gs: Vec::new(), dq: Vec::new(), da: Vec::new(), ds: Vec::new() });
    }
    if !hidden.is_multiple_of(16) || !inter.is_multiple_of(16) {
        return Err(bad(format!("experts {base}: inter {inter} and hidden {hidden} must be multiples of 16")));
    }
    let proj_q = inter * hidden / 2;
    let proj_a = inter * hidden / 16;
    let gu_q = 2 * proj_q;
    let gu_a = 2 * proj_a;
    let mut gq = vec![0u8; experts * gu_q];
    let mut ga = vec![0u8; experts * gu_a];
    let mut gs = vec![0f32; experts];
    let mut dq = vec![0u8; experts * proj_q];
    let mut da = vec![0u8; experts * proj_a];
    let mut ds = vec![0f32; experts];

    let workers = threads.clamp(1, 16).min(experts);
    let chunk = experts.div_ceil(workers);
    let lost = || bad("experts load: a worker panicked".into());

    let run_chunk = |e0: usize, gq_c: &mut [u8], ga_c: &mut [u8], gs_c: &mut [f32], dq_c: &mut [u8], da_c: &mut [u8], ds_c: &mut [f32]| -> Result<Vec<String>> {
        let mut w_buf = Vec::with_capacity(proj_q);
        let mut s_buf = Vec::with_capacity(proj_a);
        let mut local_overlaid = Vec::new();
        let count = gs_c.len();
        for i in 0..count {
            let e = e0 + i;
            let b = format!("{base}.{e}");

            let (gate_q, up_q) = gq_c[i * gu_q..(i + 1) * gu_q].split_at_mut(proj_q);
            let (gate_a, up_a) = ga_c[i * gu_a..(i + 1) * gu_a].split_at_mut(proj_a);

            let gp = format!("{b}.gate_proj");
            read_located_into(set, overlay, &mut local_overlaid, &format!("{gp}.weight"), &mut w_buf)?;
            read_located_into(set, overlay, &mut local_overlaid, &format!("{gp}.weight_scale"), &mut s_buf)?;
            let g_s2 = read_located_f32(set, overlay, &mut local_overlaid, &format!("{gp}.weight_scale_2"))?;
            modelopt_nvfp4_to_planes_into(&w_buf, &s_buf, g_s2, inter, hidden, gate_q, gate_a)?;

            let up = format!("{b}.up_proj");
            read_located_into(set, overlay, &mut local_overlaid, &format!("{up}.weight"), &mut w_buf)?;
            read_located_into(set, overlay, &mut local_overlaid, &format!("{up}.weight_scale"), &mut s_buf)?;
            let u_s2 = read_located_f32(set, overlay, &mut local_overlaid, &format!("{up}.weight_scale_2"))?;
            modelopt_nvfp4_to_planes_into(&w_buf, &s_buf, u_s2, inter, hidden, up_q, up_a)?;

            if g_s2.to_bits() != u_s2.to_bits() {
                return Err(AstralError::Invalid(format!("stack nvfp4: mat_scale {g_s2} and {u_s2} differ")));
            }
            gs_c[i] = g_s2;

            let dp = format!("{b}.down_proj");
            read_located_into(set, overlay, &mut local_overlaid, &format!("{dp}.weight"), &mut w_buf)?;
            read_located_into(set, overlay, &mut local_overlaid, &format!("{dp}.weight_scale"), &mut s_buf)?;
            let d_s2 = read_located_f32(set, overlay, &mut local_overlaid, &format!("{dp}.weight_scale_2"))?;
            modelopt_nvfp4_to_planes_into(&w_buf, &s_buf, d_s2, hidden, inter, &mut dq_c[i * proj_q..(i + 1) * proj_q], &mut da_c[i * proj_a..(i + 1) * proj_a])?;
            ds_c[i] = d_s2;
        }
        Ok(local_overlaid)
    };

    let overlaid_chunks: Vec<Result<Vec<String>>> = if workers == 1 {
        vec![run_chunk(0, &mut gq, &mut ga, &mut gs, &mut dq, &mut da, &mut ds)]
    } else {
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            let mut gq_rest = gq.as_mut_slice();
            let mut ga_rest = ga.as_mut_slice();
            let mut gs_rest = gs.as_mut_slice();
            let mut dq_rest = dq.as_mut_slice();
            let mut da_rest = da.as_mut_slice();
            let mut ds_rest = ds.as_mut_slice();
            for e0 in (0..experts).step_by(chunk) {
                let count = (experts - e0).min(chunk);
                let (gq_c, r) = gq_rest.split_at_mut(count * gu_q);
                gq_rest = r;
                let (ga_c, r) = ga_rest.split_at_mut(count * gu_a);
                ga_rest = r;
                let (gs_c, r) = gs_rest.split_at_mut(count);
                gs_rest = r;
                let (dq_c, r) = dq_rest.split_at_mut(count * proj_q);
                dq_rest = r;
                let (da_c, r) = da_rest.split_at_mut(count * proj_a);
                da_rest = r;
                let (ds_c, r) = ds_rest.split_at_mut(count);
                ds_rest = r;
                handles.push(s.spawn(move || run_chunk(e0, gq_c, ga_c, gs_c, dq_c, da_c, ds_c)));
            }
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(lost()))).collect()
        })
    };

    let mut all_overlaid = Vec::new();
    for res in overlaid_chunks {
        all_overlaid.extend(res?);
    }
    if !all_overlaid.is_empty() {
        overlaid.lock().map_err(|_| bad("overlay lock".into()))?.extend(all_overlaid);
    }
    Ok(ExpertPlanes { gq, ga, gs, dq, da, ds })
}

/// Q4-13M: the MTP block on the device: its layer (the BF16 experts quantised to NVFP4 on load, one factor per expert
/// and projection), the input projections and norms (`1 + w` applied), the head mixer.
struct MtpWeights {
    layer: Layer,
    fc_e: GemvMatrix,
    fc_h: GemvMatrix,
    enorm: DeviceBuffer<f32>,
    hnorm: DeviceBuffer<f32>,
    head: Hc,
    bytes: usize,
}

impl MtpWeights {
    fn load(l: &mut Load, s: &Qwen4Spec) -> Result<Self> {
        let (h, st, r) = (s.hidden as usize, s.hc.streams as usize, s.hc.lowrank as usize);
        let start = l.bytes;
        let hc = |l: &mut Load, base: &str, inject: bool| -> Result<Hc> {
            let mut dz = vec![format!("{base}.input_mix_weight_down.weight")];
            if inject {
                dz.push(format!("{base}.block_inject_weight.weight"));
            }
            let hc = Hc { norm: l.vec(&format!("{base}.hc_norm.weight"), true)?, dz: l.mat(&dz)?, up: l.bf16(&format!("{base}.input_mix_weight_up.weight"))?, inject };
            if hc.up.len() != st * h * r || hc.dz.n as usize != r + if inject { st } else { 0 } {
                return Err(bad(format!("{base}: up {} values, down/inject {} rows", hc.up.len(), hc.dz.n)));
            }
            Ok(hc)
        };
        let a = "mtp.layers.0.self_attn";
        let mixer = Mixer::Qsa {
            wqkvi: l.mat(&[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight"), format!("{a}.indexer.index_qk_proj.weight")])?,
            wo: l.mat(&[format!("{a}.o_proj.weight")])?,
            q_norm: l.vec(&format!("{a}.q_norm.weight"), true)?,
            k_norm: l.vec(&format!("{a}.k_norm.weight"), true)?,
            iq_norm: l.vec(&format!("{a}.indexer.q_layernorm.weight"), true)?,
            ik_norm: l.vec(&format!("{a}.indexer.k_layernorm.weight"), true)?,
        };
        let m = "mtp.layers.0.mlp";
        let (ne, inter) = (s.moe.experts as usize, s.moe.inter as usize);
        let quant = |name: &str, rows: usize, k: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<f32>)> {
            let (mut qs, mut aux, mut sc) = (Vec::with_capacity(ne * rows * k / 2), Vec::with_capacity(ne * rows * k / 16), Vec::with_capacity(ne));
            for e in 0..ne {
                let x = fused_expert_f32(l.set, name, e, rows, k)?;
                let (w, sb, s2) = mtp_expert_nvfp4(&x, rows, k)?;
                let p = modelopt_nvfp4_to_planes(&w, &sb, s2, rows, k)?;
                qs.extend_from_slice(&p.qs);
                aux.extend_from_slice(&p.aux);
                sc.push(p.mat_scale);
            }
            Ok((qs, aux, sc))
        };
        let (gq, ga, gs) = quant(&format!("{m}.experts.gate_up_proj"), 2 * inter, h)?;
        let (dq, da, ds) = quant(&format!("{m}.experts.down_proj"), h, inter)?;
        let gate_up = GemvMatrix::upload(l.ctx, GemvType::Nvfp4, 2 * inter as u32, h as u32, ne as u32, &gq, &ga, Some(&gs))?;
        let down = GemvMatrix::upload(l.ctx, GemvType::Nvfp4, h as u32, inter as u32, ne as u32, &dq, &da, Some(&ds))?;
        l.bytes += gate_up.bytes() + down.bytes() + 8 * ne;
        let moe = Moe {
            router: l.mat(&[format!("{m}.gate.weight")])?,
            gate_up,
            down,
            shared_gu: l.mat(&[format!("{m}.shared_expert.gate_proj.weight"), format!("{m}.shared_expert.up_proj.weight"), format!("{m}.shared_expert_gate.weight")])?,
            shared_down: l.mat(&[format!("{m}.shared_expert.down_proj.weight")])?,
        };
        let layer = Layer { ple: None, attn_hc: hc(l, "mtp.layers.0.attn_hyper_connection", true)?, mixer, mlp_hc: hc(l, "mtp.layers.0.mlp_hyper_connection", true)?, moe };
        let head = hc(l, "mtp.hyper_connection_mixer", false)?;
        let w = MtpWeights {
            layer,
            fc_e: l.mat(&["mtp.fc_embedding.weight".to_string()])?,
            fc_h: l.mat(&["mtp.fc_hidden.weight".to_string()])?,
            enorm: l.vec("mtp.pre_fc_norm_embedding.weight", true)?,
            hnorm: l.vec("mtp.pre_fc_norm_hidden.weight", true)?,
            head,
            bytes: 0,
        };
        if w.enorm.len() != h || w.hnorm.len() != st * h || w.fc_e.n as usize != h || w.fc_e.k as usize != h || w.fc_h.n as usize != h || w.fc_h.k as usize != h {
            return Err(bad(format!("MTP input shapes: enorm {}, hnorm {}, fc_embedding {}x{}, fc_hidden {}x{}", w.enorm.len(), w.hnorm.len(), w.fc_e.n, w.fc_e.k, w.fc_h.n, w.fc_h.k)));
        }
        Ok(MtpWeights { bytes: l.bytes - start, ..w })
    }
}

/// Q4-13M: the attached MTP draft: weights, the block's QSA state, and its buffers.
struct MtpDraft {
    w: MtpWeights,
    norm: HNorm,
    depth: usize,
    state: MixState,
    /// The last launch's final trunk streams, `[tmax][streams * hidden]`.
    th: DeviceBuffer<f32>,
    /// The block's input streams for the next MTP launch, `[tmax][streams * hidden]`.
    hin: DeviceBuffer<f32>,
    /// The trunk's streams of the last committed position (valid once a token was committed).
    carry: DeviceBuffer<f32>,
    has_carry: bool,
    /// The block's output streams of the last row it ran (the next self-fed step's input).
    selfh: DeviceBuffer<f32>,
    /// `fc_embedding . enorm(e)` per row, `[tmax][hidden]`.
    ep: DeviceBuffer<f32>,
    /// 1.0 per row and stream (the per-stream add of `ep` through `hc_inject`), and zero ids for the
    /// `fc_hidden` GEMV over every stream row.
    ones: DeviceBuffer<f32>,
    zids: DeviceBuffer<i32>,
    /// One embedding row (single-row launches).
    emb1: DeviceBuffer<u16>,
}

impl MtpDraft {
    fn state_bytes(&self) -> u64 {
        let MixState::Qsa { kv, raw, bkeys } = &self.state else { return 0 };
        [
            kv.bytes(),
            raw.bytes() + bkeys.bytes(),
            self.th.bytes() + self.hin.bytes(),
            self.carry.bytes() + self.selfh.bytes(),
            self.ep.bytes(),
            self.ones.bytes() + self.zids.bytes(),
            self.emb1.bytes(),
        ]
        .iter()
        .map(|&b| b as u64)
        .sum()
    }
}

/// A gated residual: per-stream norm, `[down; inject]` as one GEMV, `up` for the mix kernel.
struct Hc {
    norm: DeviceBuffer<f32>,
    dz: GemvMatrix,
    up: DeviceBuffer<u16>,
    inject: bool,
}

struct Ple {
    key: GemvMatrix,
    value: GemvMatrix,
    nk: DeviceBuffer<f32>,
    nq: DeviceBuffer<f32>,
    nc: DeviceBuffer<f32>,
    conv: DeviceBuffer<f32>,
    hash: PleHash,
    /// M4-E: the table's parts (`…ngram_embedding.shard_{i}.weight`), located once at load.
    parts: Vec<TensorLoc>,
    rows_per_part: usize,
    /// M4-E: threads that read a launch's rows (`ASTRAL_Q4_PLE_READERS`, 1 to 64, default 8).
    readers: usize,
    scale: f32,
}

enum Mixer {
    Gdn {
        /// [in_proj_qkv; in_proj_z].
        wqkvz: GemvMatrix,
        /// [in_proj_a; in_proj_b].
        wab: GemvMatrix,
        conv: DeviceBuffer<f32>,
        neg_a: DeviceBuffer<f32>,
        dt_bias: DeviceBuffer<f32>,
        norm: DeviceBuffer<f32>,
        out: GemvMatrix,
    },
    Qsa {
        /// [q_proj (query, gate per head); k_proj; v_proj; indexer.index_qk_proj].
        wqkvi: GemvMatrix,
        wo: GemvMatrix,
        q_norm: DeviceBuffer<f32>,
        k_norm: DeviceBuffer<f32>,
        iq_norm: DeviceBuffer<f32>,
        ik_norm: DeviceBuffer<f32>,
    },
}

struct Moe {
    router: GemvMatrix,
    gate_up: GemvMatrix,
    down: GemvMatrix,
    /// [shared gate_proj; shared up_proj; shared_expert_gate].
    shared_gu: GemvMatrix,
    shared_down: GemvMatrix,
}

struct Layer {
    ple: Option<Ple>,
    attn_hc: Hc,
    mixer: Mixer,
    mlp_hc: Hc,
    moe: Moe,
}

pub struct Weights {
    pub spec: Qwen4Spec,
    set: Arc<SafetensorsSet>,
    layers: Vec<Layer>,
    final_hc: Hc,
    lm_head: GemvMatrix,
    /// Device bytes of the weights.
    pub bytes: usize,
    /// Q4-17a: the dense trunk matrices' format, "bf16" (as released) or "q8" (`ASTRAL_Q4_DENSE=q8`): GDN
    /// `in_proj_qkv` / `in_proj_z` / `out_proj`, QSA q / k / v / indexer / o, the shared expert (with its gate row),
    /// the PLE key / value projections and lm_head. HC mixers, the router, GDN `in_proj_a` / `in_proj_b` and the MTP
    /// block stay BF16. With `ASTRAL_Q4_DENSE_KEEP` (ablations) "q8 keep <groups>": those groups stay BF16.
    pub dense: String,
    /// Q4-17e: with `ASTRAL_Q4_ARENA=1` the weights were carved from one VMM range (`Context::bump_scope`):
    /// (bytes carved, bytes of physical memory mapped); none with one `cuMemAlloc` per tensor plane (the default).
    pub arena: Option<(usize, usize)>,
    /// Q4-17Q: the routed experts' formats, "nvfp4" (the checkpoint) or "gguf" with the per-layer type counts.
    pub experts: String,
    /// L4 (v3.0.435, `ASTRAL_Q4_DENSE_Q6=1`): the largest six-bit matrix's n k (0 without one), the size of each stream's
    /// prefill unpack workspace ([`Gemv::reserve_q6_workspace`]), so that no first prefill grows one.
    q6_max: usize,
}

impl Weights {
    /// L1 (v3.0.428, `ASTRAL_Q4_HEAD_DRAFT=q8`): the LM head rows `ids` in Q8_0, quantised from the checkpoint's BF16 rows as
    /// [`Load::q8`] quantises the Q8_0 head's (each row on its own, so the same bits as those rows of that head).
    fn head_rows_q8(&self, ctx: &Arc<Context>, ids: &[u32]) -> Result<GemvMatrix> {
        let t = self.set.tensor("lm_head.weight").ok_or_else(|| bad("missing tensor lm_head.weight".into()))?;
        let [rows, cols] = t.shape.as_slice() else { return Err(bad(format!("lm_head.weight: shape {:?}", t.shape))) };
        let (n, k) = (*rows as usize, *cols as usize);
        if t.dtype != "BF16" || !k.is_multiple_of(32) || ids.iter().any(|&i| i as usize >= n) {
            return Err(bad(format!("lm_head.weight: {} {:?} for {} rows", t.dtype, t.shape, ids.len())));
        }
        let b = self.set.read("lm_head.weight", 4 << 30)?;
        if b.len() != n * k * 2 {
            return Err(bad(format!("lm_head.weight: {} bytes", b.len())));
        }
        let mut sub = Vec::with_capacity(ids.len() * k * 2);
        for &i in ids {
            sub.extend_from_slice(&b[i as usize * k * 2..(i as usize + 1) * k * 2]);
        }
        let b128 = self.dense.starts_with("q8b") && k.is_multiple_of(128);
        let mut blocks = Vec::new();
        if b128 {
            bf16_rows_q8_0_b128(&sub, k, &mut blocks)?;
        } else {
            bf16_rows_q8_0(&sub, k, &mut blocks)?;
        }
        let (qs, sc) = astral_quant::repack_q8_0(&blocks)?;
        let mut m = GemvMatrix::upload(ctx, GemvType::Q8_0, ids.len() as u32, k as u32, 1, &qs, &sc, None)?;
        m.b128 = b128;
        Ok(m)
    }

    /// Loads the release checkpoint in `dir`; `progress(layer)` after each layer.
    pub fn load(ctx: &Arc<Context>, dir: &Path, mut progress: impl FnMut(usize)) -> Result<Self> {
        let spec = Qwen4Spec::from_file(dir.join("config.json"))?;
        let set = Arc::new(SafetensorsSet::open(dir)?);
        let s = spec.clone();
        let (h, st, r) = (s.hidden as usize, s.hc.streams as usize, s.hc.lowrank as usize);
        if s.qsa.head_dim != astral_kernels::qwen4::Q4_HD || s.gdn.key_dim != 128 || s.gdn.value_dim != 128 || s.gdn.conv_kernel != 4 || s.qsa.index_kv_heads != 1 {
            return Err(bad(format!("unsupported shapes: QSA head {} GDN {}x{} conv {} indexer kv heads {}", s.qsa.head_dim, s.gdn.key_dim, s.gdn.value_dim, s.gdn.conv_kernel, s.qsa.index_kv_heads)));
        }
        // Q4-17a (default bf16): ASTRAL_Q4_DENSE=q8 loads the dense trunk matrices in Q8_0 (see Weights::dense).
        // Q4-21 (P1): ASTRAL_Q4_DENSE=q8b is q8 with one scale per 128 values of k (see bf16_rows_q8_0_b128).
        let (dense_q8, dense_b128) = match std::env::var("ASTRAL_Q4_DENSE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("bf16") => (false, false),
            Ok("q8") => (true, false),
            Ok("q8b") => (true, true),
            v => return Err(bad(format!("ASTRAL_Q4_DENSE={v:?}: want bf16, q8 or q8b"))),
        };
        // ASTRAL_Q4_DENSE_KEEP=g1,g2 (with q8): those groups stay BF16.
        const GROUPS: [&str; 5] = ["lm_head", "gdn", "qsa", "shared", "ple"];
        let dense_keep: Vec<String> = match std::env::var("ASTRAL_Q4_DENSE_KEEP") {
            Ok(v) if !v.is_empty() => v.split(',').map(str::to_string).collect(),
            _ => Vec::new(),
        };
        if let Some(g) = dense_keep.iter().find(|g| !GROUPS.contains(&g.as_str())) {
            return Err(bad(format!("ASTRAL_Q4_DENSE_KEEP: unknown group {g:?} (want {GROUPS:?})")));
        }
        if !dense_q8 && !dense_keep.is_empty() {
            return Err(bad("ASTRAL_Q4_DENSE_KEEP needs ASTRAL_Q4_DENSE=q8".into()));
        }
        // L4 (v3.0.435, default unset, B class): ASTRAL_Q4_DENSE_LOW=g1,g2 (with q8) limits those groups' Q8_0 values to
        // ±ASTRAL_Q4_DENSE_LOW_MAX (default 31) (see bf16_rows_q8_0_max).
        let dense_low: Vec<String> = match std::env::var("ASTRAL_Q4_DENSE_LOW") {
            Ok(v) if !v.is_empty() => v.split(',').map(str::to_string).collect(),
            _ => Vec::new(),
        };
        if let Some(g) = dense_low.iter().find(|g| !GROUPS.contains(&g.as_str()) || dense_keep.contains(*g)) {
            return Err(bad(format!("ASTRAL_Q4_DENSE_LOW: group {g:?} unknown or kept BF16 (want {GROUPS:?})")));
        }
        if !dense_low.is_empty() && (!dense_q8 || dense_b128) {
            return Err(bad("ASTRAL_Q4_DENSE_LOW needs ASTRAL_Q4_DENSE=q8".into()));
        }
        let dense_low_max = match std::env::var("ASTRAL_Q4_DENSE_LOW_MAX").as_deref() {
            Err(std::env::VarError::NotPresent) => 31u8,
            Ok(v) => v.parse::<u8>().ok().filter(|m| (1..=127).contains(m)).ok_or_else(|| bad(format!("ASTRAL_Q4_DENSE_LOW_MAX={v:?}: want 1..=127")))?,
            Err(e) => return Err(bad(format!("ASTRAL_Q4_DENSE_LOW_MAX: {e}"))),
        };
        // L4 (v3.0.435, default 0): ASTRAL_Q4_DENSE_Q6=1 holds the ASTRAL_Q4_DENSE_LOW groups packed in six bits (the same values,
        // so the same outputs; decode reads about a quarter fewer bytes of them). Needs ASTRAL_Q4_DENSE_LOW_MAX <= 31.
        let dense_q6 = match std::env::var("ASTRAL_Q4_DENSE_Q6").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            v => return Err(bad(format!("ASTRAL_Q4_DENSE_Q6={v:?}: want 0 or 1"))),
        };
        if dense_q6 && (dense_low.is_empty() || dense_low_max > 31) {
            return Err(bad("ASTRAL_Q4_DENSE_Q6=1 needs ASTRAL_Q4_DENSE_LOW and ASTRAL_Q4_DENSE_LOW_MAX <= 31".into()));
        }
        let dense = if !dense_q8 {
            "bf16".to_string()
        } else if dense_keep.is_empty() {
            if dense_b128 { "q8b" } else { "q8" }.to_string()
        } else {
            format!("q8 keep {}", dense_keep.join(","))
        };
        let dense = if dense_low.is_empty() { dense } else { format!("{dense} low {} max {dense_low_max}{}", dense_low.join(","), if dense_q6 { " packed q6" } else { "" }) };
        // Q4-17e (default 0): ASTRAL_Q4_ARENA=1 carves every weight allocation from one reserved VMM range instead of
        // one cuMemAlloc per tensor plane, so planes share their 2 MiB granules. The values are the same bits; only
        // the addresses (256-byte aligned, as cuMemAlloc) and the rounding change. Nothing else is allocated while
        // the scope is open: every buffer made here is a weight kept for the session.
        let arena = match std::env::var("ASTRAL_Q4_ARENA").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            v => return Err(bad(format!("ASTRAL_Q4_ARENA={v:?}: want 0 or 1"))),
        };
        let scope = if arena { Some(ctx.bump_scope(ctx.mem_info()?.1)?) } else { None };
        // Q4-17Q H-S (default unset): ASTRAL_Q4_EXPERTS_GGUF=<file> loads the routed experts of every trunk layer from
        // that GGUF's IQ blocks instead of the NVFP4 checkpoint (a numeric change, gated by H0); the MTP block's
        // experts stay as they are.
        let experts_gguf = std::env::var_os("ASTRAL_Q4_EXPERTS_GGUF").map(Gguf::open).transpose()?;
        // C1 (default 0): ASTRAL_Q4_HC_Q8=1 loads the trunk's HC down / inject stacks (and the final mixer's) in Q8_0.
        let hc_q8 = match std::env::var("ASTRAL_Q4_HC_Q8").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            v => return Err(bad(format!("ASTRAL_Q4_HC_Q8={v:?}: want 0 or 1"))),
        };
        let dense = if hc_q8 { format!("{dense} + hc q8") } else { dense };
        // Q4-21 (default unset; Swift): ASTRAL_Q4_OVERLAY=<dir> (a safetensors set) replaces the checkpoint's tensors of the
        // same names (a numeric change); every overlay tensor must be one the load reads.
        let overlay = std::env::var_os("ASTRAL_Q4_OVERLAY").map(SafetensorsSet::open).transpose()?;
        let mut l = Load {
            set: &set,
            ctx,
            bytes: 0,
            dense_q8,
            dense_b128,
            dense_keep,
            dense_low,
            dense_low_max,
            dense_q6,
            q6_max: 0,
            experts_gguf,
            hc_q8,
            overlay: overlay.as_ref(),
            overlaid: Default::default(),
        };
        let mut expert_types = std::collections::BTreeMap::<String, usize>::new();
        let hc = |l: &mut Load, base: &str, inject: bool| -> Result<Hc> {
            let mut dz = vec![format!("{base}.input_mix_weight_down.weight")];
            if inject {
                dz.push(format!("{base}.block_inject_weight.weight"));
            }
            let hc =
                Hc { norm: l.vec(&format!("{base}.hc_norm.weight"), true)?, dz: if l.hc_q8 { l.q8(&dz)? } else { l.mat(&dz)? }, up: l.bf16(&format!("{base}.input_mix_weight_up.weight"))?, inject };
            if hc.up.len() != st * h * r || hc.dz.n as usize != r + if inject { st } else { 0 } {
                return Err(bad(format!("{base}: up {} values, down/inject {} rows", hc.up.len(), hc.dz.n)));
            }
            Ok(hc)
        };
        let mut layers = Vec::with_capacity(s.layers.len());
        for (li, kind) in s.layers.iter().enumerate() {
            let b = format!("layers.{li}");
            let ple = if li as u32 == s.ple.layer {
                let p = &s.ple;
                let e = format!("{b}.ple.ple_embedding");
                let i64s = |l: &Load, n: &str| -> Result<Vec<i64>> { Ok(l.read(&format!("{e}.{n}"))?.2.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect()) };
                let hash = PleHash {
                    ngram: p.ngram as usize,
                    heads_per_ngram: p.heads_per_ngram as usize,
                    eos: i64::from(*s.eos.first().ok_or_else(|| bad("no eos_token_id".into()))?),
                    multipliers: i64s(&l, "layer_multipliers")?,
                    head_sizes: i64s(&l, "ngram_heads_vocab_sizes")?,
                    head_offsets: i64s(&l, "ngram_heads_offsets")?,
                };
                let table = format!("{PREFIX}{e}.ngram_embedding");
                let t0 = set.tensor(&format!("{table}.shard_0.weight")).ok_or_else(|| bad(format!("no {table}.shard_0.weight")))?;
                if t0.dtype != "F8_E4M3" || t0.shape.get(1).copied() != Some(u64::from(p.head_dim())) {
                    return Err(bad(format!("PLE table shard 0: {} {:?}", t0.dtype, t0.shape)));
                }
                let rows_per_part = t0.shape[0] as usize;
                let problems = hash.problems(u64::from(s.vocab), u64::from(p.parts) * rows_per_part as u64, p.vocab_divisible_by);
                if !problems.is_empty() {
                    return Err(bad(format!("PLE hash constants: {problems:?}")));
                }
                let parts = (0..p.parts)
                    .map(|i| {
                        let n = format!("{table}.shard_{i}.weight");
                        set.locate(&n).filter(|l| l.tensor().dtype == t0.dtype && l.tensor().shape == t0.shape).ok_or_else(|| bad(format!("PLE table part {n}: missing or unlike shard 0")))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let readers = match std::env::var_os("ASTRAL_Q4_PLE_READERS") {
                    None => 8,
                    Some(v) => v.to_str().and_then(|x| x.parse::<usize>().ok()).filter(|n| (1..=64).contains(n)).ok_or_else(|| bad(format!("ASTRAL_Q4_PLE_READERS={v:?}: 1 to 64")))?,
                };
                let scale = l.f32s(&format!("{e}.ngram_embedding.weight_scale"))?;
                Some(Ple {
                    key: l.dense("ple", &[format!("{b}.ple.key_proj.weight")])?,
                    value: l.dense("ple", &[format!("{b}.ple.value_proj.weight")])?,
                    nk: l.vec(&format!("{b}.ple.norm_key.weight"), true)?,
                    nq: l.vec(&format!("{b}.ple.norm_query.weight"), true)?,
                    nc: l.vec(&format!("{b}.ple.norm_conv.weight"), true)?,
                    conv: l.vec(&format!("{b}.ple.conv1d.weight"), false)?,
                    hash,
                    parts,
                    rows_per_part,
                    readers,
                    scale: *scale.first().ok_or_else(|| bad("empty PLE weight_scale".into()))?,
                })
            } else {
                None
            };
            let mixer = match kind {
                LayerKind::Gdn => {
                    let a = format!("{b}.linear_attn");
                    let a_log = l.f32s(&format!("{a}.A_log"))?;
                    let neg_a: Vec<f32> = a_log.iter().map(|x| -x.exp()).collect();
                    Mixer::Gdn {
                        wqkvz: l.dense("gdn", &[format!("{a}.in_proj_qkv.weight"), format!("{a}.in_proj_z.weight")])?,
                        wab: l.mat(&[format!("{a}.in_proj_a.weight"), format!("{a}.in_proj_b.weight")])?,
                        conv: l.vec(&format!("{a}.conv1d.weight"), false)?,
                        neg_a: DeviceBuffer::from_slice(ctx, &neg_a)?,
                        dt_bias: l.vec(&format!("{a}.dt_bias"), false)?,
                        norm: l.vec(&format!("{a}.norm.weight"), false)?,
                        out: l.dense("gdn", &[format!("{a}.out_proj.weight")])?,
                    }
                }
                LayerKind::Qsa => {
                    let a = format!("{b}.self_attn");
                    Mixer::Qsa {
                        wqkvi: l.dense("qsa", &[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight"), format!("{a}.indexer.index_qk_proj.weight")])?,
                        wo: l.dense("qsa", &[format!("{a}.o_proj.weight")])?,
                        q_norm: l.vec(&format!("{a}.q_norm.weight"), true)?,
                        k_norm: l.vec(&format!("{a}.k_norm.weight"), true)?,
                        iq_norm: l.vec(&format!("{a}.indexer.q_layernorm.weight"), true)?,
                        ik_norm: l.vec(&format!("{a}.indexer.k_layernorm.weight"), true)?,
                    }
                }
            };
            let m = format!("{b}.mlp");
            let (gate_up, down) = if l.experts_gguf.is_some() {
                l.experts_iq(li, s.moe.experts as usize, s.moe.inter as usize, h)?
            } else {
                l.experts(&format!("{m}.experts"), s.moe.experts as usize, s.moe.inter as usize, h)?
            };
            *expert_types.entry(format!("{:?}/{:?}", gate_up.ty, down.ty)).or_default() += 1;
            let moe = Moe {
                router: l.mat(&[format!("{m}.gate.weight")])?,
                gate_up,
                down,
                shared_gu: l.dense("shared", &[format!("{m}.shared_expert.gate_proj.weight"), format!("{m}.shared_expert.up_proj.weight"), format!("{m}.shared_expert_gate.weight")])?,
                shared_down: l.dense("shared", &[format!("{m}.shared_expert.down_proj.weight")])?,
            };
            layers.push(Layer { ple, attn_hc: hc(&mut l, &format!("{b}.attn_hyper_connection"), true)?, mixer, mlp_hc: hc(&mut l, &format!("{b}.mlp_hyper_connection"), true)?, moe });
            progress(li);
        }
        let final_hc = hc(&mut l, "hyper_connection_mixer", false)?;
        // L1 (v3.0.427, B class): ASTRAL_Q4_HEAD=nvfp4 quantises the LM head to NVFP4 at load and runs it on tensor cores
        // (gemv.cu astral_gemv_nvfp4_tc: half the bytes of the Q8_0 head, the same bits for any number of tokens a launch).
        // L1 (v3.0.428, B class): ASTRAL_Q4_HEAD=hybrid keeps the ASTRAL_Q4_DRAFT_VOCAB rows as the Q8_0 head's and runs the others
        // in NVFP4 on tensor cores (HX35: the all-NVFP4 head moved the target's top token often enough to cost 3-4% of the drafts).
        let head = match std::env::var("ASTRAL_Q4_HEAD").as_deref() {
            Err(_) | Ok("" | "dense") => HeadKind::Dense,
            Ok("nvfp4") => HeadKind::Nvfp4,
            Ok("hybrid") => HeadKind::Hybrid,
            Ok(v) => return Err(bad(format!("ASTRAL_Q4_HEAD={v} (dense, nvfp4 or hybrid)"))),
        };
        let lm_head = match head {
            HeadKind::Dense => l.dense("lm_head", &["lm_head.weight".to_string()])?,
            HeadKind::Nvfp4 => l.head_nvfp4("lm_head.weight")?,
            HeadKind::Hybrid => {
                let ids = draft_vocab_ids()?.ok_or_else(|| bad("ASTRAL_Q4_HEAD=hybrid needs ASTRAL_Q4_DRAFT_VOCAB (its rows stay Q8_0)".into()))?;
                l.head_hybrid("lm_head.weight", &ids)?
            }
        };
        let bytes = l.bytes;
        let dense = match &overlay {
            None => dense,
            Some(o) => {
                let used = l.overlaid.lock().map_err(|_| bad("overlay lock".into()))?;
                let unused: Vec<&str> = o.names().filter(|n| !used.contains(*n)).collect();
                if !unused.is_empty() {
                    return Err(bad(format!("ASTRAL_Q4_OVERLAY: {} tensors the load does not read, e.g. {:?}", unused.len(), &unused[..unused.len().min(4)])));
                }
                format!("{dense} + overlay {}", used.len())
            }
        };
        let dense = match head {
            HeadKind::Dense => dense,
            HeadKind::Nvfp4 => format!("{dense} + head nvfp4"),
            HeadKind::Hybrid => format!("{dense} + head hybrid"),
        };
        let arena = scope.map(astral_gpu::BumpScope::finish).transpose()?;
        let experts = match &l.experts_gguf {
            None => "nvfp4".to_string(),
            Some(_) => format!("gguf {}", expert_types.iter().map(|(t, n)| format!("{t} x{n}")).collect::<Vec<_>>().join(", ")),
        };
        Ok(Self { spec, set: set.clone(), layers, final_hc, lm_head, bytes, dense, arena, experts, q6_max: l.q6_max })
    }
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

/// Q4-14d: f16 copies of the routed slots' inputs (`Gemv::launch_mma`'s activations) and its work lists.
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
    /// L4 (`ASTRAL_Q4_HC_MMA_MIN=m`, 1..=16, default 16; B class below 17): the mix takes the tensor-core path above for launches of
    /// more than `m` tokens, so verifies of `m + 1` to 16 tokens too (their rows then differ from a one-token launch in the last bits).
    hc_min: u32,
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
    /// Q4-21 (`ASTRAL_Q4_NOREP1=1`): a one-token launch outside P1 / sorted MoE reads `inp` for every slot (x_stride 0) instead
    /// of rep_rows' copies: the same inputs, one launch fewer.
    norep1: bool,
    /// Q4-21 (`ASTRAL_Q4_IQ_SWQ=1`, with SWQ8, IQ_RAW and IQ_W8): the IQ gate_up kernel applies SwiGLU and quantises in its epilogue.
    iq_swq: bool,
    /// Q4-21 (`ASTRAL_Q4_COMB_INJ=1`, with HC_LAZY): the MoE leaves its combine to hc_step's lazy inject (one kernel).
    comb_inj: bool,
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
    /// L4 (`ASTRAL_Q4_PF_BF16S=1` or `ASTRAL_Q4_PF_F16S=1`, B class): 16-bit residual streams (BF16, or f16 under PF_F16S, the format the
    /// kernel ops read from the same variables) for prefill launches on the lazy HC path; `xbf` says the current launch keeps its
    /// streams here instead of in `x` (set by launch_kernels).
    xb: Option<DeviceBuffer<u16>>,
    xbf: bool,
    /// L4 (`ASTRAL_Q4_PF_Y16=1`, with PF_F16S; B class): in those launches the routed experts' down GEMM stores `y` in f16 (in `y`'s
    /// memory) where it takes the IQ t128w kernel; `y16_now` says the current MoE did (set by the MoE, taken by its combine).
    y16: bool,
    y16_now: bool,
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
    gdn_scratch: DeviceBuffer<f32>,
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
/// the verify read-ahead to launches of at most t tokens: it helps at 2 tokens and costs from 4; `ASTRAL_Q4_AHEAD_VHC=<blocks>`,
/// default 0, reads only the HC matrices (dz and up) ahead for the wider verify launches). At a visit's start a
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
    grid_hc: u32,
    budget: usize,
    /// Q4-19b: also read the HC mixers' BF16 up matrices (`ASTRAL_Q4_AHEAD_UP=1`).
    up: bool,
}

impl Ahead {
    fn from_env(ctx: &Arc<Context>) -> Result<Option<Self>> {
        let grid = match std::env::var("ASTRAL_Q4_AHEAD").as_deref() {
            Err(_) | Ok("0") => return Ok(None),
            Ok(v) => v.parse::<u32>().ok().filter(|g| (1..=1024).contains(g)).ok_or_else(|| bad(format!("ASTRAL_Q4_AHEAD={v} (0 to 1024 blocks)")))?,
        };
        let grid_v = match std::env::var("ASTRAL_Q4_AHEAD_V").as_deref() {
            Err(_) => grid,
            Ok(v) => v.parse::<u32>().ok().filter(|g| *g <= 1024).ok_or_else(|| bad(format!("ASTRAL_Q4_AHEAD_V={v} (0 to 1024 blocks)")))?,
        };
        let vmax = match std::env::var("ASTRAL_Q4_AHEAD_VMAX").as_deref() {
            Err(_) => 8,
            Ok(v) => v.parse::<usize>().ok().filter(|t| (1..=16).contains(t)).ok_or_else(|| bad(format!("ASTRAL_Q4_AHEAD_VMAX={v} (1 to 16 tokens)")))?,
        };
        let grid_hc = match std::env::var("ASTRAL_Q4_AHEAD_VHC").as_deref() {
            Err(_) => 0,
            Ok(v) => v.parse::<u32>().ok().filter(|g| *g <= 1024).ok_or_else(|| bad(format!("ASTRAL_Q4_AHEAD_VHC={v} (0 to 1024 blocks)")))?,
        };
        let mb = match std::env::var("ASTRAL_Q4_AHEAD_MB").as_deref() {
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
            grid_hc,
            budget: mb << 20,
            up: match std::env::var("ASTRAL_Q4_AHEAD_UP").as_deref() {
                Err(_) | Ok("0") => false,
                Ok("1") => true,
                Ok(v) => return Err(bad(format!("ASTRAL_Q4_AHEAD_UP={v} (0 or 1)"))),
            },
        }))
    }

    /// Queues the read of `tail` (the rest of this visit's layer) then `head` (the next visit's) on a lane
    /// forked from `stream`, up to the byte budget.
    fn launch(&mut self, q4: &Qwen4Ops, stream: &Stream, t: usize, tail: &Layer, head: Option<&Layer>) -> Result<()> {
        let (grid, hc_only) = if t == 1 {
            (self.grid, false)
        } else if t <= self.vmax {
            (self.grid_v, false)
        } else {
            (self.grid_hc, true)
        };
        if grid == 0 {
            return Ok(());
        }
        let mut parts: Vec<AheadSpan> = Vec::with_capacity(AHEAD_SPANS);
        let mat = |m: &GemvMatrix, p: &mut Vec<AheadSpan>| {
            p.extend(AheadSpan::of(&m.qs));
            p.extend(AheadSpan::of(&m.aux));
        };
        if hc_only {
            mat(&tail.mlp_hc.dz, &mut parts);
            parts.extend(AheadSpan::of(&tail.mlp_hc.up));
            if let Some(n) = head {
                mat(&n.attn_hc.dz, &mut parts);
                parts.extend(AheadSpan::of(&n.attn_hc.up));
            }
        } else {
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
        let level = match std::env::var("ASTRAL_Q4_GRAPH").as_deref() {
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
    /// Q4-21 (`ASTRAL_Q4_PF_PIN=1`): `emb` and `ple` were already copied to the device (queued after the previous launch).
    preloaded: bool,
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

/// KV-3 (`ASTRAL_Q4_LAZY=1`): verifies that never overwrite the recurrent state (GDN conv tails and recurrences, PLE conv histories) with
/// their own rows. A commit only notes how many rows were kept; the next verify makes their updates from this record before its own
/// rows, so a step takes no snapshot and a commit no restore and no second pass over the state. The operations and their order are
/// those of a snapshot, a verify and a [`CommitMode::StateOnly`] commit: the same bits. Whatever else reads the state calls
/// [`Session::settle`] first. State buffers reach the kernels as offsets from their state's base (in a table of the launch's rows), so the
/// graphs fit every state of the block pool.
struct Lazy {
    rows: Qwen4Rows,
    /// `ASTRAL_Q4_GDN_FUSE=1`: a GDN visit's conv and prep in one launch, its conv state updated by the recurrence's (the same bits).
    gdn_fuse: bool,
    /// `ASTRAL_Q4_ATTN_FUSE=1`: the sparse attention, its merge and its gate in one launch (the same bits): its counters.
    attn_fuse: Option<DeviceBuffer<u32>>,
    tab: DeviceBuffer<u64>,
    tab_pin: PinnedBuffer<u64>,
    /// The rows of the last verify, and those of the next.
    rec: [LazyRec; 2],
    last: usize,
    /// Verifies recorded so far ([`Unmade`]).
    nth: u64,
    /// The parts of the last merged verify: first row, rows, PLE token history before them.
    parts: Vec<(usize, usize, Vec<i64>)>,
    /// Set while a lazy launch's kernels are launched or captured: conversations in the table.
    run: Option<u32>,
    /// Keyed by (rows, 0 for [`Session::settle`]; the record written, or settled; conversations).
    execs: Vec<((usize, usize, u32), astral_gpu::GraphExec)>,
    /// The PLE token history before the open step.
    history: Vec<i64>,
    open: bool,
}

/// KV-3: the rows `k0 .. k0 + k` of record `nth` whose updates a state still lacks (k = 0: none). They must be made before the record after
/// the next one is written, which overwrites them: a state that comes too late is refused ([`Session::seg`]).
#[derive(Debug, Clone, Copy, Default)]
struct Unmade {
    nth: u64,
    k0: u32,
    k: u32,
}

/// KV-3: one conversation in a merged verify ([`Session::verify_shares`]): its state (None: the session's own) and its anchor and drafts
/// (none: only the updates its state lacks are made).
pub struct Share<'a> {
    pub slot: Option<&'a mut StateSlot>,
    pub tokens: &'a [u32],
}

/// KV-3: the inputs of the recurrent updates of a verify's rows, per GDN visit and per PLE visit in plan order.
struct LazyRec {
    gdn: Vec<LazyGdn>,
    ple: Vec<DeviceBuffer<f32>>,
}

/// KV-3: a GDN visit's projections (`[rows][qkv + z]`, `[rows][2 vh]`), then its prepared rows (`[rows][qkv]`, beta, g).
struct LazyGdn {
    qkvz: DeviceBuffer<f32>,
    ab: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    beta: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>,
}

impl LazyGdn {
    fn rows(&self) -> GdnRows<'_, DeviceBuffer<f32>> {
        GdnRows { qkv: &self.qkv, beta: &self.beta, g: &self.g }
    }
}

impl Lazy {
    /// None without `ASTRAL_Q4_LAZY=1`.
    fn from_env(ctx: &Arc<Context>, reg: &KernelRegistry, sp: &Qwen4Spec, plan: &ExecutionPlan, s: &Scratch, capacity: u32, kv8: bool, looped: bool) -> Result<Option<Self>> {
        let on = |k: &str| match std::env::var(k).as_deref() {
            Err(_) | Ok("0") => Ok(false),
            Ok("1") => Ok(true),
            Ok(v) => Err(bad(format!("{k}={v} (0 or 1)"))),
        };
        let (gdn_fuse, idx_fuse, attn_fuse) = (on("ASTRAL_Q4_GDN_FUSE")?, on("ASTRAL_Q4_IDX_FUSE")?, on("ASTRAL_Q4_ATTN_FUSE")?);
        if !on("ASTRAL_Q4_LAZY")? {
            return if gdn_fuse || idx_fuse || attn_fuse { Err(bad("ASTRAL_Q4_GDN_FUSE, _IDX_FUSE and _ATTN_FUSE need ASTRAL_Q4_LAZY=1".into())) } else { Ok(None) };
        }
        let (x, kb) = (idx_shape(sp, capacity), sp.qsa.block_topk());
        let nb = (capacity / sp.qsa.compress) as usize;
        if !kv8 || looped || s.lmax > ROWS_MAX || !Qwen4Rows::idx_ok(x, kb) || s.scores.len() < s.lmax * nb || s.kept.len() < Qwen4Rows::kept_rows(x, kb, s.lmax as u32) * kb as usize {
            return Err(bad(format!("ASTRAL_Q4_LAZY=1 needs ASTRAL_Q4_KV=fp8, the trunk plan, verifies of at most {ROWS_MAX} rows ({}) and room for their scores", s.lmax)));
        }
        let g = &sp.gdn;
        let (vh, qkvw) = (g.value_heads as usize, ((2 * g.key_heads + g.value_heads) * g.key_dim) as usize);
        let row = qkvw + (g.value_heads * g.value_dim) as usize;
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, ROWS_MAX * n);
        let count = |f: &dyn Fn(&Visit) -> bool| plan.visits.iter().filter(|v| f(v)).count();
        let (n_gdn, n_ple) = (count(&|v| v.kind == LayerKind::Gdn), count(&|v| v.ple_inject));
        let rec = || -> Result<LazyRec> {
            Ok(LazyRec {
                gdn: (0..n_gdn).map(|_| Ok(LazyGdn { qkvz: z(row)?, ab: z(2 * vh)?, qkv: z(qkvw)?, beta: z(vh)?, g: z(vh)? })).collect::<Result<_>>()?,
                ple: (0..n_ple).map(|_| z((sp.hidden * sp.hc.streams) as usize)).collect::<Result<_>>()?,
            })
        };
        let mut rows = Qwen4Rows::new(reg)?;
        if idx_fuse {
            rows.set_idx_fuse(Some((DeviceBuffer::zeroed(ctx, ROWS_MAX)?, IDX_SOLO)))?;
        }
        Ok(Some(Self {
            rows,
            gdn_fuse,
            attn_fuse: if attn_fuse { Some(DeviceBuffer::zeroed(ctx, ROWS_MAX * sp.qsa.heads as usize)?) } else { None },
            tab: DeviceBuffer::zeroed(ctx, TABLE_WORDS)?,
            tab_pin: PinnedBuffer::zeroed(ctx, TABLE_WORDS)?,
            rec: [rec()?, rec()?],
            last: 0,
            nth: 0,
            parts: Vec::new(),
            run: None,
            execs: Vec::new(),
            history: Vec::new(),
            open: false,
        }))
    }
}

fn no_lazy() -> AstralError {
    bad("no lazy verify set up".into())
}

fn idx_shape(sp: &Qwen4Spec, capacity: u32) -> IdxShape {
    let q = &sp.qsa;
    IdxShape { heads: q.index_heads, dim: q.index_head_dim, compress: q.compress, rotary: q.rotary_dim, theta: q.rope_theta as f32, eps: sp.rms_eps as f32, capacity }
}

/// KV-3: what a visit of a lazy verify needs: the kernels, the rows table, the state's base address, the conversations in the table, and
/// the visit's part of the record it writes and of the one before.
struct LazyVisit<'a> {
    k: &'a Qwen4Rows,
    gdn_fuse: bool,
    attn_fuse: Option<&'a DeviceBuffer<u32>>,
    tab: &'a DeviceBuffer<u64>,
    base: u64,
    segs: u32,
    gdn: Option<(&'a mut LazyGdn, &'a LazyGdn)>,
    ple: Option<(&'a mut DeviceBuffer<f32>, &'a DeviceBuffer<f32>)>,
}

/// Copies of the state a launch overwrites in place, taken by [`Session::verify`].
struct Snapshot {
    /// Per GDN slot: conv tail, recurrence.
    gdn: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    ple_conv: Vec<DeviceBuffer<f32>>,
    ple_history: Vec<i64>,
    /// L4 (`ASTRAL_Q4_SNAP_BATCH=1`, read when the snapshot is allocated): snapshot and restore as one chunked copy launch each.
    batch_on: bool,
    batch: Option<SnapBatch>,
}

/// L4 (`ASTRAL_Q4_SNAP_BATCH=1`): the chunk lists of [`Qwen4Ops::copy_chunks`] for the snapshot (live to copy) and the restore (copy
/// to live), built for the buffer addresses in `key` and rebuilt when they change.
struct SnapBatch {
    key: Vec<u64>,
    save: DeviceBuffer<u64>,
    restore: DeviceBuffer<u64>,
    n: u32,
}

/// L4: the (live, copy, bytes) triples of the snapshot in buffer order, flattened, or None when one is not 16-byte aligned.
fn snap_pairs(gdn: &[MixState], ple_conv: &[DeviceBuffer<f32>], snap: &Snapshot) -> Option<Vec<u64>> {
    let mut v = Vec::with_capacity(3 * (2 * snap.gdn.len() + snap.ple_conv.len()));
    let mut push = |a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>| {
        let (pa, pb, n) = (a.dptr(), b.dptr(), (a.len() * 4) as u64);
        v.extend([pa, pb, n]);
        pa % 16 == 0 && pb % 16 == 0 && n % 16 == 0 && a.len() == b.len()
    };
    let mut ok = true;
    for (m, (c2, s2)) in gdn.iter().zip(&snap.gdn) {
        let MixState::Gdn { conv, ssm } = m else {
            return None;
        };
        ok &= push(conv, c2);
        ok &= push(ssm, s2);
    }
    for (c, c2) in ple_conv.iter().zip(&snap.ple_conv) {
        ok &= push(c, c2);
    }
    ok.then_some(v)
}

/// L4: the chunk list (64 KiB chunks) of the triples in `key`, from live to copy (`save`) or back.
fn snap_chunks(key: &[u64], save: bool) -> Vec<u64> {
    const CH: u64 = 64 << 10;
    let mut d = Vec::new();
    for &[live, copy, n] in key.as_chunks::<3>().0 {
        let (dst, src) = if save { (copy, live) } else { (live, copy) };
        let mut off = 0;
        while off < n {
            let len = (n - off).min(CH);
            d.extend([dst + off, src + off, len / 16]);
            off += len;
        }
    }
    d
}

/// Q4-18: the in-place state at a committed boundary ([`Session::checkpoint`]), kept apart from the verify snapshot:
/// GDN conv tails and recurrences, PLE conv histories and token history, the draft's context ring, and per QSA state the
/// raw indexer keys of the block still open at the boundary (pos % c rows): they live in a ring of tmax + c - 1 rows that
/// a longer run past the boundary overwrites, and the block's key is pooled from them once a later launch completes it.
/// The other QSA rows past the boundary need no copy: they are rewritten before anything reads them, as after a rollback.
pub struct Checkpoint {
    pos: u32,
    resets: u64,
    gdn: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    raw_tail: Vec<DeviceBuffer<f32>>,
    ple_conv: Vec<DeviceBuffer<f32>>,
    ple_history: Vec<i64>,
    draft: Vec<DeviceBuffer<f32>>,
}

/// Q4-23 (`ASTRAL_Q4_PARK`): a session's state parked on the device ([`Session::park`]).
pub struct Parked {
    ck: Checkpoint,
    kv: Vec<QsaKv>,
    bkeys: Vec<DeviceBuffer<f32>>,
}

impl Parked {
    /// The boundary it holds.
    pub fn pos(&self) -> u32 {
        self.ck.pos
    }

    /// Device bytes it holds.
    pub fn bytes(&self) -> usize {
        4 * self.ck.floats() + self.kv.iter().map(QsaKv::bytes).sum::<usize>() + self.bkeys.iter().map(DeviceBuffer::bytes).sum::<usize>()
    }
}

/// KV-1 (`ASTRAL_Q4_KVPOOL`): the state of one conversation at a committed boundary, in an address range of its own whose blocks come
/// from the pool all conversations share: every QSA layer's K rows, then its V rows, each region mapped as far as the conversation
/// reaches; then, always mapped while the state is in use, everything of fixed size (FP8 scales, indexer keys, GDN and PLE state,
/// the draft's context ring). The session runs on one of them; another conversation runs by exchanging it for its own
/// ([`Session::swap_state`]), which copies nothing. The graphs captured on its addresses go with it.
pub struct StateSlot {
    gdn: Vec<MixState>,
    qsa: Vec<MixState>,
    ple_conv: Vec<DeviceBuffer<f32>>,
    ple_history: Vec<i64>,
    ring: (Vec<DeviceBuffer<f32>>, Vec<DeviceBuffer<f32>>),
    pos: u32,
    txn: StateTxn,
    resets: u64,
    execs: Vec<((usize, usize, bool), astral_gpu::GraphExec)>,
    draft_graph: Option<astral_gpu::GraphExec>,
    /// KV-2: the snapshot's chunk lists for this state's addresses, and a prefill's next rows built ahead.
    snap_batch: Option<SnapBatch>,
    staged: Option<Staged>,
    unmade: Unmade,
    unfed: Unmade,
    mem: SlotMem,
}

/// KV-1: a state's address range and the K / V rows mapped in each of its regions.
struct SlotMem {
    range: Arc<PagedRange>,
    rows: usize,
    /// Counted by the pool: how many states exist.
    _alive: Arc<()>,
}

impl StateSlot {
    /// The boundary it holds.
    pub fn pos(&self) -> u32 {
        self.pos
    }

    /// KV-3: whether its recurrent state still lacks the last verify's kept rows ([`Session::settle_slots`]).
    pub fn lacks(&self) -> bool {
        self.unmade.k > 0 || self.unfed.k > 0
    }

    /// KV-3: its K / V rows are mapped up to this one.
    pub fn rows_ready(&self) -> usize {
        self.mem.rows
    }

    /// Device bytes mapped for it.
    pub fn bytes(&self) -> usize {
        self.mem.range.mapped() * self.mem.range.granule()
    }
}

/// KV-1: maps the K / V rows of `m` below `rows` (at most `cap`). False, with nothing changed, when the pool has too few free blocks.
fn map_rows(p: &KvPool, m: &mut SlotMem, cap: u32, rows: usize) -> Result<bool> {
    let rows = rows.min(cap as usize);
    if rows <= m.rows {
        return Ok(true);
    }
    let (sh, g) = (&p.shape, p.blocks.granule());
    let (old, new) = (sh.blocks(m.rows, g), sh.blocks(rows, g));
    if p.blocks.available() < 2 * sh.layers * (new - old) {
        return Ok(false);
    }
    for r in 0..2 * sh.layers {
        if !m.range.map(r * sh.region + old, new - old)? {
            return Err(bad("the block pool ran short during a reservation".into()));
        }
    }
    m.rows = (new * g / sh.row).min(cap as usize);
    Ok(true)
}

/// KV-1: buffer lengths of one state and where its regions lie.
struct SlotShape {
    /// Bytes of a K (or V) row of one layer, and blocks of one region at full capacity.
    row: usize,
    region: usize,
    layers: usize,
    fp8: bool,
    /// K / V elements and scales of one layer at full capacity.
    kv: usize,
    scales: usize,
    raw: usize,
    bkeys: usize,
    gdn: Vec<(usize, usize)>,
    ple: Vec<usize>,
    /// The draft ring's buffers (K, then V) and their length.
    ring: (usize, usize),
    fixed_blocks: usize,
}

impl SlotShape {
    /// Lengths (f32) of the fixed-size buffers in carving order.
    fn fixed(&self) -> Vec<usize> {
        let mut v = Vec::new();
        for _ in 0..self.layers {
            if self.fp8 {
                v.extend([self.scales, self.scales]);
            }
            v.extend([self.raw, self.bkeys]);
        }
        v.extend(self.gdn.iter().flat_map(|&(c, s)| [c, s]));
        v.extend(&self.ple);
        v.extend(std::iter::repeat_n(self.ring.1, self.ring.0));
        v
    }

    /// Blocks a region takes for `rows` rows.
    fn blocks(&self, rows: usize, granule: usize) -> usize {
        (rows * self.row).div_ceil(granule)
    }

    /// The first fixed block.
    fn fixed_at(&self) -> usize {
        2 * self.layers * self.region
    }
}

/// Bytes of f32 buffers of `lens` carved one after another at 256-byte steps.
fn carved_bytes(lens: &[usize]) -> usize {
    lens.iter().map(|n| (4 * n).next_multiple_of(256)).sum()
}

/// KV-1: the blocks every conversation's state shares.
struct KvPool {
    blocks: Arc<BlockPool>,
    shape: SlotShape,
    /// States of no conversation (nothing mapped), kept for their addresses and graphs.
    spare: std::sync::Mutex<Vec<StateSlot>>,
    alive: Arc<()>,
    /// The most states at a time, the session's included.
    max: usize,
}

impl Checkpoint {
    /// The boundary it holds.
    pub fn pos(&self) -> u32 {
        self.pos
    }
}

/// Q4-24: one device buffer's first `elems` elements in a host extent.
#[derive(Clone, Copy, Debug)]
struct HostPart {
    e: Extent,
    elems: usize,
}

/// Q4-24: a [`Checkpoint`] in host extents, its parts in [`Checkpoint::parts`] order.
struct HostCk {
    pos: u32,
    resets: u64,
    ple_history: Vec<i64>,
    parts: Vec<HostPart>,
}

/// Q4-24 (`ASTRAL_Q4_HOST_PARK`): a parked state in page-locked host memory ([`Session::park_to_host`],
/// [`Session::park_host_direct`]) with its conversation's prompt-end checkpoint; back by [`Session::unpark_host`], bit for bit.
pub struct HostParked {
    ck: HostCk,
    /// Per QSA layer: the K and V rows below the boundary (and with FP8 their scales).
    kv: Vec<Vec<HostPart>>,
    bkeys: Vec<HostPart>,
    chain: Option<HostCk>,
}

impl HostParked {
    /// The boundary it holds.
    pub fn pos(&self) -> u32 {
        self.ck.pos
    }

    /// Whether it holds the conversation's prompt-end checkpoint.
    pub fn has_chain_checkpoint(&self) -> bool {
        self.own_chain().is_some()
    }

    /// The prompt-end checkpoint, when it is of the parked run: one of another run has other K / V rows below it, and must not
    /// become valid with this state.
    fn own_chain(&self) -> Option<&HostCk> {
        self.chain.as_ref().filter(|c| c.resets == self.ck.resets)
    }

    /// Host bytes it holds.
    pub fn bytes(&self) -> usize {
        self.parts().map(|p| p.e.len).sum()
    }

    fn parts(&self) -> impl Iterator<Item = &HostPart> {
        self.ck.parts.iter().chain(self.kv.iter().flatten()).chain(&self.bkeys).chain(self.chain.iter().flat_map(|c| &c.parts))
    }

    /// Its extents back to `hs` (once every copy into or out of them has completed).
    pub fn release(self, hs: &mut HostStore) {
        for p in self.parts() {
            hs.free(p.e);
        }
    }
}

/// Q4-24: device buffers copied into new host extents on one stream; [`ToHost::undo`] gives them back.
struct ToHost<'a> {
    hs: &'a mut HostStore,
    st: &'a Stream,
    got: Vec<HostPart>,
    /// Whether a new host chunk may be taken now ([`HostStore::alloc`]).
    grow: bool,
    /// KV-2: the copies are listed here instead of queued ([`HostMove`]).
    later: Option<VecDeque<Piece>>,
}

/// KV-2: one copy between a paged range and a host chunk, not queued yet.
struct Piece {
    range: Arc<PagedRange>,
    at: usize,
    chunk: usize,
    off: usize,
    bytes: usize,
}

/// KV-2: the largest single copy of a [`HostMove`]: a round's own small uploads and reads wait for the one under way. Measured beside
/// decode: at 8 MiB a round, 64 KiB pieces cost a round 1-2%, 2 MiB ones 2-3%.
const PIECE: usize = 64 << 10;

/// The copy of elements `from .. from + elems` of `b` to or from byte `to` of extent `e`, in pieces.
fn pieces<T: DeviceCopy>(v: &mut VecDeque<Piece>, b: &DeviceBuffer<T>, from: usize, elems: usize, e: Extent, to: usize) -> Result<()> {
    let (range, base) = b.paged().ok_or_else(|| bad("a background copy of a buffer outside the block pool".into()))?;
    let (w, total) = (size_of::<T>(), elems * size_of::<T>());
    if from + elems > b.len() || to + total > e.len {
        return Err(bad("a background copy past its buffer".into()));
    }
    let mut o = 0;
    while o < total {
        let bytes = PIECE.min(total - o);
        v.push_back(Piece { range: range.clone(), at: base + from * w + o, chunk: e.chunk, off: e.off + to + o, bytes });
        o += bytes;
    }
    Ok(())
}

/// KV-2: a state on its way to or from the host while others run: copies queued a few at a time ([`HostMove::pump`]). Neither end is
/// freed, unmapped or written before it finished or was stopped.
pub struct HostMove {
    list: VecDeque<Piece>,
    to_host: bool,
    done: Event,
    queued: bool,
}

impl HostMove {
    /// Once the copies queued last have ended, queues up to `budget` more bytes on `st` (always the same stream). True when all are
    /// done.
    pub fn pump(&mut self, hs: &mut HostStore, st: &Stream, budget: usize) -> Result<bool> {
        if self.queued && !self.done.query()? {
            return Ok(false);
        }
        self.queued = false;
        if self.list.is_empty() {
            return Ok(true);
        }
        let mut left = budget.max(1);
        while left > 0
            && let Some(p) = self.list.pop_front()
        {
            // Queued from here on, also when this one fails: the ones before it run.
            self.queued = true;
            left = left.saturating_sub(p.bytes);
            if self.to_host {
                p.range.copy_out_async(p.at, p.bytes, hs.mem_mut(p.chunk)?, p.off, st)?;
            } else {
                p.range.copy_in_async(p.at, p.bytes, hs.mem(p.chunk)?, p.off, st)?;
            }
        }
        self.done.record(st)?;
        Ok(false)
    }

    /// The rest at once; returns when done.
    pub fn flush(&mut self, hs: &mut HostStore, st: &Stream) -> Result<()> {
        while !self.pump(hs, st, usize::MAX)? {
            st.synchronize()?;
        }
        Ok(())
    }

    /// Queues nothing more and waits for what is queued: either end may go then.
    pub fn stop(&mut self, st: &Stream) -> Result<()> {
        self.list.clear();
        st.synchronize()?;
        self.queued = false;
        Ok(())
    }
}

impl ToHost<'_> {
    /// The first `elems` elements of `b` into a new extent; false when none fits.
    fn put<T: DeviceCopy>(&mut self, b: &DeviceBuffer<T>, elems: usize) -> Result<bool> {
        let Some(e) = self.hs.alloc(elems * size_of::<T>(), self.grow) else { return Ok(false) };
        self.got.push(HostPart { e, elems });
        match &mut self.later {
            Some(v) => pieces(v, b, 0, elems, e, 0)?,
            None => b.copy_range_to_host_async(0, elems, self.hs.mem_mut(e.chunk)?, e.off, self.st)?,
        }
        Ok(true)
    }

    fn ck(&mut self, ck: &Checkpoint) -> Result<Option<HostCk>> {
        let k = self.got.len();
        for b in ck.parts() {
            if !self.put(b, b.len())? {
                return Ok(None);
            }
        }
        Ok(Some(HostCk { pos: ck.pos, resets: ck.resets, ple_history: ck.ple_history.clone(), parts: self.got[k..].to_vec() }))
    }

    /// KV-1: the in-place state of `sl` as [`Session::checkpoint`] and [`ToHost::ck`] would leave it on the host, read where it is.
    fn slot_ck(&mut self, sl: &StateSlot, q: &QsaSpec) -> Result<Option<HostCk>> {
        let k = self.got.len();
        for m in &sl.gdn {
            let MixState::Gdn { conv, ssm } = m else { return Err(bad("a QSA state among the GDN slots".into())) };
            if !(self.put(conv, conv.len())? && self.put(ssm, ssm.len())?) {
                return Ok(None);
            }
        }
        let (cmp, idim) = (q.compress as usize, q.index_head_dim as usize);
        let (tail, open) = ((cmp - 1) * idim, sl.pos as usize % cmp);
        for m in &sl.qsa {
            let MixState::Qsa { raw, .. } = m else { return Err(bad("a GDN state among the QSA slots".into())) };
            let Some(e) = self.hs.alloc(4 * tail, self.grow) else { return Ok(None) };
            self.got.push(HostPart { e, elems: tail });
            let ring = raw.len() / idim;
            for j in 0..open {
                let p = sl.pos as usize - open + j;
                match &mut self.later {
                    Some(v) => pieces(v, raw, (p % ring) * idim, idim, e, 4 * j * idim)?,
                    None => raw.copy_range_to_host_async((p % ring) * idim, idim, self.hs.mem_mut(e.chunk)?, e.off + 4 * j * idim, self.st)?,
                }
            }
        }
        for b in sl.ple_conv.iter().chain(&sl.ring.0).chain(&sl.ring.1) {
            if !self.put(b, b.len())? {
                return Ok(None);
            }
        }
        Ok(Some(HostCk { pos: sl.pos, resets: sl.resets, ple_history: sl.ple_history.clone(), parts: self.got[k..].to_vec() }))
    }

    /// A parked state: `ck`, then per QSA layer its K / V rows and block keys below `ck`'s boundary, then `chain`.
    fn state<'b>(&mut self, ck: &Checkpoint, layers: &[(&'b QsaKv, &'b DeviceBuffer<f32>)], q: &QsaSpec, chain: Option<&Checkpoint>) -> Result<Option<HostParked>> {
        match self.ck(ck)? {
            Some(h) => self.rows(h, layers, q, chain),
            None => Ok(None),
        }
    }

    /// [`ToHost::state`] after its checkpoint `hck`.
    fn rows<'b>(&mut self, hck: HostCk, layers: &[(&'b QsaKv, &'b DeviceBuffer<f32>)], q: &QsaSpec, chain: Option<&Checkpoint>) -> Result<Option<HostParked>> {
        let n = hck.pos as usize;
        let (kvh, hd, cmp, idim) = (q.kv_heads as usize, q.head_dim as usize, q.compress as usize, q.index_head_dim as usize);
        let (e, s) = (n * kvh * hd, n * kvh);
        let (mut kv, mut bkeys) = (Vec::with_capacity(layers.len()), Vec::with_capacity(layers.len()));
        for &(x, b) in layers {
            let k = self.got.len();
            let ok = match x {
                QsaKv::F16 { kc, vc } => self.put(kc, e)? && self.put(vc, e)?,
                QsaKv::Fp8 { kc, vc, ks, vs } => self.put(kc, e)? && self.put(vc, e)? && self.put(ks, s)? && self.put(vs, s)?,
            };
            if !ok {
                return Ok(None);
            }
            kv.push(self.got[k..].to_vec());
            let nb = (n.div_ceil(cmp) * idim).min(b.len());
            if !self.put(b, nb)? {
                return Ok(None);
            }
            bkeys.push(self.got[self.got.len() - 1]);
        }
        let chain = match chain {
            Some(c) => match self.ck(c)? {
                Some(h) => Some(h),
                None => return Ok(None),
            },
            None => None,
        };
        Ok(Some(HostParked { ck: hck, kv, bkeys, chain }))
    }

    /// Waits for the copies queued and gives every extent back.
    fn undo(self) {
        let _ = self.st.synchronize();
        for p in self.got {
            self.hs.free(p.e);
        }
    }
}

/// Q4-24: `p`'s elements back into the first ones of `b` (exactly `want` of them), on `st`.
fn from_host<T: DeviceCopy>(b: &mut DeviceBuffer<T>, p: &HostPart, want: usize, hs: &HostStore, st: &Stream) -> Result<()> {
    if p.elems != want {
        return Err(bad(format!("host part of {} elements for {want}", p.elems)));
    }
    b.copy_range_from_host_async(0, hs.mem(p.e.chunk)?, p.e.off, want, st)
}

/// Q4-24: `h` into `ck` (of the same shapes), on `st`.
fn ck_from_host(ck: &mut Checkpoint, h: &HostCk, hs: &HostStore, st: &Stream) -> Result<()> {
    for (b, p) in ck.parts_mut().zip(&h.parts) {
        let n = b.len();
        from_host(b, p, n, hs, st)?;
    }
    ck.ple_history.clone_from(&h.ple_history);
    (ck.pos, ck.resets) = (h.pos, h.resets);
    Ok(())
}

/// Q4-24: whether `h` has `ck`'s parts (count and lengths).
fn same_shape(h: &HostCk, ck: &Checkpoint) -> bool {
    h.parts.len() == ck.parts().count() && h.parts.iter().zip(ck.parts()).all(|(p, b)| p.elems == b.len())
}

/// Q4-24: whether `h` has parts matching `lens` (count and element lengths), without allocating GPU buffers.
fn same_shape_lens(h: &HostCk, lens: &[usize]) -> bool {
    h.parts.len() == lens.len() && h.parts.iter().zip(lens).all(|(p, &n)| p.elems == n)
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

/// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): the most candidates [`Session::cand_rows`] returns for one row.
pub const SAMPLE_CAP: usize = 4096;
/// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): the most `astral_q4_sample_cand` launches [`Session::cand_rows`] makes.
pub const SAMPLE_TRIES: usize = 10;
/// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): candidate buffer, per-row spans, and reusable pinned staging buffers for [`Session::cand_rows`].
struct Cand {
    buf: DeviceBuffer<u32>,
    spans: DeviceBuffer<f32>,
    spans_pin: PinnedBuffer<f32>,
    head_pin: PinnedBuffer<u32>,
    body_pin: PinnedBuffer<u32>,
}

/// S4-a: the selection's scratch and output for up to `rows` rows, the head of the output on the host (its first `3 rows` words and
/// [`CAND_PAIRS`] pairs, copied behind the kernels), and what the last selection launched ahead was for (rows, span bits, top_k).
struct CandSel {
    sel: DeviceBuffer<u32>,
    out: DeviceBuffer<u32>,
    host: PinnedBuffer<u8>,
    body_pin: Option<PinnedBuffer<u32>>,
    rows: usize,
    ahead: Option<(usize, u32, usize)>,
}
/// Candidates copied with the heads: more are read in a second copy.
const CAND_PAIRS: usize = 2048;

/// S4-a: a row's largest finite logit and its candidates (None: read the row whole), as [`Session::cand_rows`] returns them.
type RowCands = (f32, Option<Vec<(u32, f32)>>);

/// Q4-18: what one session keeps between requests to skip a prompt's computed prefix: the tokens its state holds
/// (when known) and the last prompt with the checkpoint taken right after its prefill. A new prompt that extends the
/// held tokens continues from the state; one that extends the last prompt rewinds to its checkpoint (a chat client
/// sends the history again, the assistant's turn re-rendered); any other starts cold. The prefill of the rest runs in
/// other launches than a cold one, so the P1 path's results are close to, not bit-identical with, a cold prefill.
#[derive(Default)]
pub struct PrefixCache {
    hist: Option<Vec<u32>>,
    ck_prompt: Vec<u32>,
    ck: Option<Checkpoint>,
    /// Q4-21 (`ASTRAL_Q4_REUSE_CK=<tokens>`, 0: off): host checkpoints every `every` prompt positions ([`PrefixCache::mark`]),
    /// ascending; `kv` the tokens the session's state chain holds since its last reset (a mark at p is usable for a prompt
    /// that shares kv's first p tokens). A request that leaves the held tokens part-way (a rewritten history, a branch)
    /// rewinds to the last usable mark instead of starting cold.
    every: usize,
    /// The session's launch size: a prefill from an unaligned start takes its marks at start + k * step, so that the split
    /// leaves its launches (and so its results) as they are without marks.
    step: usize,
    marks: Vec<HostCheckpoint>,
    kv: Vec<u32>,
    /// Q4-21 (`ASTRAL_Q4_REUSE_TAIL=<n>`, 0: off; audit F5): also a host checkpoint at the end of each prompt's prefill (from the
    /// end-of-prompt checkpoint, no second device copy), the newest `tails` kept: a session that grows in small appends takes
    /// no grid marks, and a history edited inside its last turn then rewinds to the previous request's prompt end.
    tails: usize,
    /// Q4-21 (`ASTRAL_Q4_REUSE_END=<tokens>`, 0: off, with marks): also a host mark at the last launch boundary of a prefill
    /// at least `end` tokens before its prompt's end, the newest END_MARKS kept: a reworded ask at the end of a long turn then
    /// rewinds to within a launch of it instead of to the last grid mark.
    end: usize,
    /// Q4-21 (`ASTRAL_Q4_REUSE_END_IN=1`, with REUSE_END): for a prefill of at least `step` tokens the end mark is at exactly
    /// `end` tokens before the prompt's end, inside the last launch (which is split there; P1: the split launches' results are
    /// close to, not bit-identical with, the unsplit one's).
    end_inner: bool,
    /// Q4-21 (`ASTRAL_Q4_REUSE_END_IN_MIN=<tokens>`): the shortest prefill whose end mark goes inside its last launch (at least
    /// `step`): the split costs about one launch, small against a long prefill.
    end_inner_min: usize,
    /// Page-locked blocks of dropped marks, reused by later ones.
    pool: Vec<PinnedBuffer<f32>>,
    /// The stream marks are copied to the host on, beside the prefill ([`PrefixCache::reserve`] makes it), and whether a copy
    /// may still run ([`PrefixCache::settle`]).
    copy: Option<Stream>,
    pending: bool,
    /// Recorded on the session's stream after a mark's device checkpoint; the copy stream waits for it (no host wait).
    ready: Option<Event>,
    /// KV-2: no block is allocated beyond the reserved ones: a mark that finds none free is left out ([`PrefixCache::with_cap`]).
    capped: bool,
}

/// KV-2 (`ASTRAL_Q4_SESSIONS`): what a [`PrefixCache`] knows of one running conversation, kept while another has its turn. Given back
/// through the cache ([`PrefixCache::chain_of`]), which waits for the copies its marks may still be in.
#[derive(Default)]
pub struct Held {
    hist: Option<Vec<u32>>,
    ck_prompt: Vec<u32>,
    ck: Option<Checkpoint>,
    kv: Vec<u32>,
    marks: Vec<HostCheckpoint>,
}

impl Held {
    pub fn of(c: Chain) -> Self {
        Held { hist: c.hist, ck_prompt: c.ck_prompt, ck: c.ck, kv: c.kv, marks: Vec::new() }
    }

    /// The prompt-end checkpoint, when it holds one.
    pub fn checkpoint(&self) -> Option<&Checkpoint> {
        self.ck.as_ref()
    }

    /// The prompt-end checkpoint back from the host.
    pub fn put_checkpoint(&mut self, ck: Option<Checkpoint>) {
        self.ck = ck;
    }
}

/// Q4-23 (`ASTRAL_Q4_PARK`): a parked conversation's [`PrefixCache`] part (without marks).
pub struct Chain {
    hist: Option<Vec<u32>>,
    ck_prompt: Vec<u32>,
    ck: Option<Checkpoint>,
    kv: Vec<u32>,
}

impl Chain {
    /// Q4-26: a shared prefix's chain: its history is the prefix (no prompt-end checkpoint).
    pub fn prefix(tokens: Vec<u32>) -> Self {
        Chain { hist: Some(tokens.clone()), ck_prompt: Vec::new(), ck: None, kv: tokens }
    }

    /// Prompt tokens a continue (`prompt` extends the held history) or a rewind (it extends the last prompt, `ck` held) skips.
    fn hit(&self, prompt: &[u32], ck: bool) -> usize {
        match &self.hist {
            Some(h) if !h.is_empty() && h.len() < prompt.len() && prompt.starts_with(h) => h.len(),
            _ if ck && !self.ck_prompt.is_empty() && self.ck_prompt.len() < prompt.len() && prompt.starts_with(&self.ck_prompt) => self.ck_prompt.len(),
            _ => 0,
        }
    }

    /// [`Chain::hit`] with its own checkpoint.
    pub fn hit_of(&self, prompt: &[u32]) -> usize {
        self.hit(prompt, self.ck.is_some())
    }

    /// The tokens the parked state holds.
    pub fn held(&self) -> usize {
        self.hist.as_ref().map_or(0, Vec::len)
    }

    /// The prompt-end checkpoint, to re-validate at [`Session::unpark`].
    pub fn checkpoint_mut(&mut self) -> Option<&mut Checkpoint> {
        self.ck.as_mut()
    }

    /// Device bytes of its checkpoint.
    pub fn bytes(&self) -> usize {
        self.ck.as_ref().map_or(0, |c| 4 * c.floats())
    }

    /// Q4-24: [`Chain::hit`] with or without the rewind to the prompt-end checkpoint (a host-parked conversation holds it on the
    /// host, not here).
    pub fn hit_with(&self, prompt: &[u32], ck: bool) -> usize {
        self.hit(prompt, ck)
    }

    /// Q4-24: the prompt-end checkpoint taken out (its device memory goes with it).
    pub fn take_checkpoint(&mut self) -> Option<Checkpoint> {
        self.ck.take()
    }

    /// Q4-24: the prompt-end checkpoint back (restored from the host).
    pub fn put_checkpoint(&mut self, ck: Option<Checkpoint>) {
        self.ck = ck;
    }

    /// Q4-24: the prompt-end checkpoint, when the chain holds one.
    pub fn checkpoint(&self) -> Option<&Checkpoint> {
        self.ck.as_ref()
    }
}

/// Q4-21 (ASTRAL_Q4_REUSE_END): end marks kept ([`PrefixCache::mark`]).
pub const END_MARKS: usize = 2;

/// Q4-21: a [`Checkpoint`] copied to page-locked host memory ([`PrefixCache::mark`]): its f32 buffers in one block, in the
/// order [`Checkpoint::parts`] lists them.
pub struct HostCheckpoint {
    pos: u32,
    /// Taken at a prompt's end ([`PrefixCache::prefilled`]), not at a grid point.
    tail: bool,
    /// Q4-21 (ASTRAL_Q4_REUSE_END): taken at the last launch boundary before a prompt's last `end` tokens
    /// ([`PrefixCache::end_point`]), not at a grid point.
    end: bool,
    resets: u64,
    buf: PinnedBuffer<f32>,
    ple_history: Vec<i64>,
}

impl Checkpoint {
    /// Every f32 buffer, in a fixed order (GDN conv / recurrence pairs, the QSA raw tails, PLE convs, the draft ring).
    fn parts(&self) -> impl Iterator<Item = &DeviceBuffer<f32>> {
        self.gdn.iter().flat_map(|(a, b)| [a, b]).chain(&self.raw_tail).chain(&self.ple_conv).chain(&self.draft)
    }

    fn parts_mut(&mut self) -> impl Iterator<Item = &mut DeviceBuffer<f32>> {
        self.gdn.iter_mut().flat_map(|(a, b)| [a, b]).chain(&mut self.raw_tail).chain(&mut self.ple_conv).chain(&mut self.draft)
    }

    /// f32 values it holds.
    fn floats(&self) -> usize {
        self.parts().map(DeviceBuffer::len).sum()
    }
}

impl Session {
    /// Q4-21: `ck` into `h` (sized [`Checkpoint::floats`]) on `copy` (asynchronous: the caller waits on `copy` before it reads
    /// `h` or writes `ck`), or on the session's stream when `copy` is None (returns once done).
    fn checkpoint_to_host(&self, ck: &Checkpoint, h: &mut HostCheckpoint, copy: Option<&Stream>) -> Result<()> {
        if h.buf.len() != ck.floats() {
            return Err(bad(format!("host checkpoint of {} values for {}", h.buf.len(), ck.floats())));
        }
        let st = copy.unwrap_or(&self.stream);
        let mut at = 0;
        for p in ck.parts() {
            p.copy_to_pinned_async(&mut h.buf, at, st)?;
            at += p.len();
        }
        if copy.is_none() {
            self.stream.synchronize()?;
        }
        h.ple_history.clone_from(&ck.ple_history);
        (h.pos, h.resets) = (ck.pos, ck.resets);
        Ok(())
    }

    /// Q4-21: `h` back into `ck`, ordered before anything later on the session's stream.
    fn checkpoint_from_host(&self, ck: &mut Checkpoint, h: &HostCheckpoint) -> Result<()> {
        if h.buf.len() != ck.floats() {
            return Err(bad(format!("host checkpoint of {} values for {}", h.buf.len(), ck.floats())));
        }
        let mut at = 0;
        for p in ck.parts_mut() {
            let n = p.len();
            p.copy_from_pinned_at_async(&h.buf, at, &self.stream)?;
            at += n;
        }
        ck.ple_history.clone_from(&h.ple_history);
        (ck.pos, ck.resets) = (h.pos, h.resets);
        Ok(())
    }
}

impl Drop for PrefixCache {
    /// A mark's host copy may still run into a block the drop frees.
    fn drop(&mut self) {
        let _ = self.settle();
    }
}

impl PrefixCache {
    /// Prepares `s` for `prompt` (reset, rewound or left as it is); returns how many of its tokens the state holds
    /// and the path: "continue", "rewind" or "cold".
    pub fn begin(&mut self, s: &mut Session, prompt: &[u32]) -> Result<(usize, &'static str)> {
        self.settle()?;
        if let Some(h) = &self.hist
            && !h.is_empty()
            && h.len() < prompt.len()
            && prompt.starts_with(h)
            && s.committed() == h.len() as u64
            && s.usable().is_ok()
        {
            let n = h.len();
            self.kv = prompt[..n].to_vec();
            self.drop_marks(|p| p <= n);
            return Ok((n, "continue"));
        }
        if let Some(ck) = &self.ck
            && !self.ck_prompt.is_empty()
            && self.ck_prompt.len() < prompt.len()
            && prompt.starts_with(&self.ck_prompt)
            && s.rewind(ck).is_ok()
        {
            let n = self.ck_prompt.len();
            self.hist = Some(self.ck_prompt.clone());
            self.kv = prompt[..n].to_vec();
            self.drop_marks(|p| p <= n);
            return Ok((n, "rewind"));
        }
        // Q4-21 (ASTRAL_Q4_REUSE_CK): the last mark inside the prefix the prompt shares with the held tokens.
        let shared = self.kv.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        if let Some(i) = self.marks.iter().rposition(|m| m.pos as usize <= shared && (m.pos as usize) < prompt.len())
            && let Some(ck) = self.ck.as_mut()
        {
            // The device checkpoint is the staging buffer: the end-of-prompt one it held is gone.
            self.ck_prompt.clear();
            if s.checkpoint_from_host(ck, &self.marks[i]).is_ok() && s.rewind(ck).is_ok() {
                let n = self.marks[i].pos as usize;
                self.drop_marks(|p| p <= n);
                self.kv.truncate(n);
                self.hist = Some(self.kv.clone());
                return Ok((n, "mark"));
            }
        }
        self.start_over();
        s.reset()?;
        Ok((0, "cold"))
    }

    /// Nothing the cache knows holds for the session's next run. The device checkpoint's buffers stay for the next one, but not the
    /// prompt it was taken for: a request parked before its prefill ended would take it along as its own.
    fn start_over(&mut self) {
        self.hist = None;
        self.ck_prompt.clear();
        self.drop_marks(|_| false);
        self.kv.clear();
    }

    /// Q4-23 (`ASTRAL_Q4_PARK`): prompt tokens [`PrefixCache::begin`] would skip for `prompt` (continue, rewind or mark).
    pub fn hit(&self, prompt: &[u32]) -> usize {
        let shared = self.kv.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let mark = self.marks.iter().map(|m| m.pos as usize).filter(|&p| p <= shared && p < prompt.len()).max().unwrap_or(0);
        let chain = Chain { hist: self.hist.clone(), ck_prompt: self.ck_prompt.clone(), ck: None, kv: Vec::new() };
        chain.hit(prompt, self.ck.is_some()).max(mark)
    }

    /// Q4-23: the tokens the session's state holds when they are known and `s` is at their end (a state worth parking).
    pub fn parkable(&self, s: &Session) -> Option<usize> {
        self.hist.as_ref().map(Vec::len).filter(|&n| n > 0 && s.committed() == n as u64)
    }

    /// Q4-23: the conversation's history and prompt-end checkpoint taken out (the marks dropped): the cache starts empty.
    pub fn take_chain(&mut self) -> Result<Chain> {
        self.settle()?;
        self.drop_marks(|_| false);
        let kv = std::mem::take(&mut self.kv);
        Ok(Chain { hist: self.hist.take(), ck_prompt: std::mem::take(&mut self.ck_prompt), ck: self.ck.take(), kv })
    }

    /// Q4-23: a parked conversation's history and checkpoint back, after [`Session::unpark`] restored its state.
    pub fn put_chain(&mut self, c: Chain) -> Result<()> {
        self.settle()?;
        self.drop_marks(|_| false);
        self.hist = c.hist;
        self.ck_prompt = c.ck_prompt;
        if c.ck.is_some() {
            self.ck = c.ck;
        }
        self.kv = c.kv;
        Ok(())
    }

    /// KV-2: exchanges what the cache knows of its conversation for `h`. No wait: a mark's host copy may go on.
    pub fn exchange(&mut self, h: &mut Held) {
        std::mem::swap(&mut self.hist, &mut h.hist);
        std::mem::swap(&mut self.ck_prompt, &mut h.ck_prompt);
        std::mem::swap(&mut self.ck, &mut h.ck);
        std::mem::swap(&mut self.kv, &mut h.kv);
        std::mem::swap(&mut self.marks, &mut h.marks);
    }

    /// KV-2: `h` as a parked conversation's chain, its marks' blocks back.
    pub fn chain_of(&mut self, h: Held) -> Result<Chain> {
        let w = self.settle();
        self.pool.extend(h.marks.into_iter().map(|m| m.buf));
        w?;
        Ok(Chain { hist: h.hist, ck_prompt: h.ck_prompt, ck: h.ck, kv: h.kv })
    }

    /// KV-2: the prompt-end checkpoint of the cache's conversation back from the host.
    pub fn put_checkpoint(&mut self, ck: Option<Checkpoint>) -> Result<()> {
        self.settle()?;
        self.ck = ck;
        Ok(())
    }

    /// KV-2: whether the state `s` runs on can still go back to its last prompt's end (its tokens past it need not be known).
    pub fn rewindable(&self, s: &Session) -> bool {
        !self.ck_prompt.is_empty() && self.ck.as_ref().is_some_and(|c| c.resets == s.resets && c.pos <= s.pos)
    }

    /// KV-2: whether the device checkpoint exists (the next one is written into it).
    pub fn has_checkpoint(&self) -> bool {
        self.ck.is_some()
    }

    /// KV-2: marks only in the blocks [`PrefixCache::reserve`] allocated: several running conversations share them.
    pub fn with_cap(mut self, on: bool) -> Self {
        self.capped = on;
        self
    }

    /// After `prompt`'s prefill: the checkpoint at its end.
    pub fn prefilled(&mut self, s: &mut Session, prompt: &[u32]) -> Result<()> {
        self.settle()?;
        self.ck_prompt.clear();
        s.checkpoint(&mut self.ck)?;
        self.ck_prompt = prompt.to_vec();
        self.hist = Some(prompt.to_vec());
        self.kv = prompt.to_vec();
        self.tail_mark(s)
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_TAIL): the end-of-prompt checkpoint copied to a host mark on the copy stream (after the device
    /// checkpoint, no host wait); the oldest tail marks beyond `tails` go back to the pool.
    fn tail_mark(&mut self, s: &Session) -> Result<()> {
        if self.tails == 0 || self.copy.is_none() || self.ready.is_none() {
            return Ok(());
        }
        let Some((pos, floats)) = self.ck.as_ref().map(|c| (c.pos, c.floats())) else { return Ok(()) };
        self.drop_marks(|p| p < pos as usize);
        let ntail = self.marks.iter().filter(|m| m.tail).count();
        if ntail >= self.tails {
            let old: Vec<u32> = self.marks.iter().filter(|m| m.tail).take(ntail + 1 - self.tails).map(|m| m.pos).collect();
            self.drop_marks(|p| !old.contains(&(p as u32)));
        }
        if self.capped && self.pool.is_empty() {
            return Ok(());
        }
        let buf = match self.pool.pop() {
            Some(b) if b.len() == floats => b,
            _ => PinnedBuffer::zeroed(&s.ctx, floats)?,
        };
        let mut h = HostCheckpoint { pos, tail: true, end: false, resets: 0, buf, ple_history: Vec::new() };
        if let (Some(c), Some(e)) = (&self.copy, &self.ready) {
            e.record(&s.stream)?;
            c.wait_event(e)?;
        }
        self.pending = true;
        let r = s.checkpoint_to_host(self.ck.as_ref().ok_or_else(|| bad("tail mark: no checkpoint".into()))?, &mut h, self.copy.as_ref());
        if r.is_err() {
            let _ = self.settle();
        }
        r?;
        self.marks.push(h);
        Ok(())
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_TAIL): keep a host mark at each of the last `n` prompt ends (needs marks: `every` > 0 and
    /// [`PrefixCache::reserve`]).
    pub fn with_tails(mut self, n: usize) -> Self {
        self.tails = n;
        self
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_END): a host mark at the last launch boundary at least `n` tokens before each prompt's end
    /// ([`PrefixCache::end_point`]; needs marks).
    pub fn with_end(mut self, n: usize) -> Self {
        self.end = n;
        self
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_END_IN): the end mark of a long prefill inside its last launch ([`PrefixCache::end_point`]).
    pub fn with_end_inner(mut self, on: bool) -> Self {
        self.end_inner = on;
        self
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_END_IN_MIN): the shortest prefill whose end mark goes inside its last launch.
    pub fn with_end_inner_min(mut self, n: usize) -> Self {
        self.end_inner_min = n;
        self
    }

    /// Q4-21 (ASTRAL_Q4_REUSE_END): the last launch boundary (start + k * step, k >= 1) of a prefill from `start` of a prompt
    /// of `len` tokens that is at least `end` tokens before `len`; None when off or when there is none.
    pub fn end_point(&self, start: usize, len: usize) -> Option<usize> {
        if self.end == 0 || self.every == 0 {
            return None;
        }
        if self.end_inner && len >= start + self.step.max(self.end_inner_min) {
            // Only the last mark may leave the launch grid: none when a grid point lies at or past it.
            let p = len.checked_sub(self.end)?;
            let after = self.mark_points(start, len).last().is_some_and(|&g| g >= p);
            return ((start + 1..len).contains(&p) && !after).then_some(p);
        }
        let last = len.checked_sub(self.end)?;
        let p = start + last.checked_sub(start)? / self.step * self.step;
        (start + 1..len).contains(&p).then_some(p)
    }

    /// Q4-21: a prefix cache that also keeps host checkpoints every `every` positions (0: none) of a session launching
    /// `step` (tmax) tokens at a time.
    pub fn with_marks(every: usize, step: usize) -> Self {
        let mut pc = Self::default();
        pc.every = every;
        pc.step = step.max(1);
        pc
    }

    /// Q4-21: the positions in (start, len) at which a prefill from `start` of a prompt of `len` tokens stops for a mark: per
    /// multiple of `every` past start, the first launch boundary (start + k * step) at or after it.
    pub fn mark_points(&self, start: usize, len: usize) -> Vec<usize> {
        let mut v: Vec<usize> = Vec::new();
        if self.every == 0 {
            return v;
        }
        let mut m = (start / self.every + 1) * self.every;
        while m < len {
            let p = start + (m - start).div_ceil(self.step) * self.step;
            if p < len && v.last() != Some(&p) {
                v.push(p);
            }
            m += self.every;
        }
        v
    }

    /// Q4-21: a host checkpoint at the committed boundary; `held` is the prompt's first committed() tokens; `end`: the
    /// prefill's end point ([`PrefixCache::end_point`]), of which the newest END_MARKS are kept.
    pub fn mark(&mut self, s: &mut Session, held: &[u32], end: bool) -> Result<()> {
        if s.committed() != held.len() as u64 {
            return Err(bad(format!("mark at {} with {} tokens held", s.committed(), held.len())));
        }
        if self.capped && self.pool.is_empty() {
            return Ok(());
        }
        self.settle()?;
        self.ck_prompt.clear();
        match (&self.copy, &self.ready) {
            (Some(c), Some(e)) => {
                s.checkpoint_on(&mut self.ck, false)?;
                e.record(&s.stream)?;
                c.wait_event(e)?;
            }
            _ => s.checkpoint(&mut self.ck)?,
        }
        let (pos, floats) = self.ck.as_ref().map(|c| (c.pos, c.floats())).ok_or_else(|| bad("mark: no checkpoint".into()))?;
        self.drop_marks(|p| p < pos as usize);
        let buf = match self.pool.pop() {
            Some(b) if b.len() == floats => b,
            _ => PinnedBuffer::zeroed(&s.ctx, floats)?,
        };
        let mut h = HostCheckpoint { pos, tail: false, end, resets: 0, buf, ple_history: Vec::new() };
        // Q4-21 (audit F6): pending before the copies are queued, and on a failure part-way the queued ones are waited for
        // before the block is freed.
        self.pending = self.copy.is_some();
        let r = s.checkpoint_to_host(self.ck.as_ref().ok_or_else(|| bad("mark: no checkpoint".into()))?, &mut h, self.copy.as_ref());
        if r.is_err() {
            let _ = self.settle();
        }
        r?;
        self.marks.push(h);
        self.kv = held.to_vec();
        let ends: Vec<u32> = self.marks.iter().filter(|m| m.end).map(|m| m.pos).collect();
        if ends.len() > END_MARKS {
            let old = &ends[..ends.len() - END_MARKS];
            self.drop_marks(|p| !old.contains(&(p as u32)));
        }
        Ok(())
    }

    /// Q4-21: page-locked blocks for `n` marks allocated ahead (after a first checkpoint of `s`, at its current boundary), so
    /// that no request pays for the allocations.
    pub fn reserve(&mut self, s: &mut Session, n: usize) -> Result<()> {
        self.settle()?;
        if self.copy.is_none() {
            self.copy = Some(Stream::new(&s.ctx)?);
            self.ready = Some(Event::new_untimed(&s.ctx)?);
        }
        s.checkpoint(&mut self.ck)?;
        let f = self.ck.as_ref().map_or(0, Checkpoint::floats);
        while self.pool.len() < n {
            self.pool.push(PinnedBuffer::zeroed(&s.ctx, f)?);
        }
        Ok(())
    }

    /// Q4-21: waits for the last mark's host copy (it reads the device checkpoint and writes its block).
    fn settle(&mut self) -> Result<()> {
        if std::mem::take(&mut self.pending)
            && let Some(c) = &self.copy
        {
            c.synchronize()?;
        }
        Ok(())
    }

    /// Q4-21: keeps the marks whose position satisfies `keep`, the others' blocks back to the pool.
    fn drop_marks(&mut self, keep: impl Fn(usize) -> bool) {
        let (kept, gone): (Vec<_>, Vec<_>) = std::mem::take(&mut self.marks).into_iter().partition(|m| keep(m.pos as usize));
        self.marks = kept;
        self.pool.extend(gone.into_iter().map(|m| m.buf));
    }

    /// Q4-21: the marks held and their host bytes.
    pub fn marks(&self) -> (usize, usize) {
        (self.marks.len(), self.marks.iter().map(|m| 4 * m.buf.len() + 8 * m.ple_history.len()).sum())
    }

    /// After a request that ran to its end: `out` is what it generated, in order; the state holds the prompt and the
    /// first `committed() - prompt.len()` of them (otherwise, e.g. a consumed stop token, the held tokens are unknown).
    pub fn finished(&mut self, s: &Session, prompt: &[u32], out: &[u32]) {
        let held = s.committed() as usize;
        self.hist = (held >= prompt.len() && held <= prompt.len() + out.len()).then(|| {
            let mut h = prompt.to_vec();
            h.extend_from_slice(&out[..held - prompt.len()]);
            h
        });
        if let Some(h) = &self.hist {
            self.kv.clone_from(h);
        }
    }

    /// The held tokens are unknown (a cancelled or failed request); the checkpoint stays until the next reset.
    pub fn forget(&mut self) {
        self.hist = None;
    }
}

fn txn_err(e: TxnError) -> AstralError {
    bad(format!("state transaction: {e}"))
}

/// LQ-R02 negative controls: deliberate defects of the looped trunk, each of which the R02 gates must
/// catch (`None` runs the loop as checked by R01, bit for bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoopFault {
    #[default]
    None,
    /// The gates of each extra pass folded with the other remaining-passes row.
    Rem,
    /// The gates without their pass and rem rows (the unfolded base).
    Unfolded,
    /// The entry and mixer norms scale by `w` instead of `1 + w`.
    Norm,
    /// No cross-pass mixers.
    NoMix,
    /// An extra-pass visit runs on the state of its weight layer's trunk visit.
    Shared,
}

impl LoopFault {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "none" => Self::None,
            "rem" => Self::Rem,
            "unfolded" => Self::Unfolded,
            "norm" => Self::Norm,
            "nomix" => Self::NoMix,
            "shared" => Self::Shared,
            _ => return None,
        })
    }
}

/// LQ-R01: a looped trunk of fixed T on the device: the workspace entry and the cross-pass mixers of
/// a checked [`LoopRef`] (F32 low-rank matrices on the f32 GEMV, norms in the `1 + w` form), the
/// gates of each extra pass folded and through tanh on the host ([`LoopRef::folded_tanh`]).
pub struct LoopWeights {
    pub core: Range<u32>,
    pub passes: u32,
    pub fault: LoopFault,
    s_hat: SHatMode,
    norm_s: DeviceBuffer<f32>,
    norm_a: DeviceBuffer<f32>,
    entry_a: GemvMatrix,
    entry_b: GemvMatrix,
    /// Per extra pass (index p - 1).
    tgs: Vec<DeviceBuffer<f32>>,
    tgm: Vec<DeviceBuffer<f32>>,
    mixers: Vec<LoopMixer>,
}

struct LoopMixer {
    layer: u32,
    norm: DeviceBuffer<f32>,
    a: GemvMatrix,
    b: GemvMatrix,
    tg: Vec<DeviceBuffer<f32>>,
    tdk: Vec<DeviceBuffer<f32>>,
}

impl LoopWeights {
    /// The loop of `lr` at `passes` (1 ..= max_passes; 1 runs the trunk through the looped plan).
    pub fn upload(ctx: &Arc<Context>, lr: &LoopRef, passes: u32) -> Result<Self> {
        Self::upload_with(ctx, lr, passes, LoopFault::None)
    }

    /// [`Self::upload`] with an LQ-R02 negative control built in (`LoopFault::None`: the same upload).
    pub fn upload_with(ctx: &Arc<Context>, lr: &LoopRef, passes: u32, fault: LoopFault) -> Result<Self> {
        let c = &lr.cfg;
        if passes == 0 || passes > c.max_passes {
            return Err(bad(format!("loop: {passes} passes, the checkpoint allows 1..={}", c.max_passes)));
        }
        let f = match fault {
            LoopFault::Rem => lr.folded_tanh_wrong(passes, true),
            LoopFault::Unfolded => lr.folded_tanh_wrong(passes, false),
            _ => lr.folded_tanh(passes),
        };
        let v = |x: &[f32]| -> Result<DeviceBuffer<f32>> {
            let mut b = DeviceBuffer::<f32>::zeroed(ctx, x.len())?;
            b.copy_from_slice(x)?;
            Ok(b)
        };
        let norm = |w: &[f64]| v(&w.iter().map(|x| if fault == LoopFault::Norm { *x as f32 } else { (1.0 + x) as f32 }).collect::<Vec<f32>>());
        let mat = |w: &[f64], n: usize, k: usize| -> Result<GemvMatrix> {
            if w.len() != n * k {
                return Err(bad(format!("loop matrix of {} values, expected {n} x {k}", w.len())));
            }
            let raw: Vec<u8> = w.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
            GemvMatrix::upload(ctx, GemvType::F32, n as u32, k as u32, 1, &raw, &[], None)
        };
        let sd = c.streams * c.hidden;
        let e = &lr.entry;
        Ok(Self {
            core: c.core.clone(),
            passes,
            fault,
            s_hat: c.s_hat,
            norm_s: norm(&e.norm_s)?,
            norm_a: norm(&e.norm_a)?,
            entry_a: mat(&e.a, c.entry_rank, 2 * sd)?,
            entry_b: mat(&e.b, sd, c.entry_rank)?,
            tgs: f.state.iter().map(|x| v(x)).collect::<Result<_>>()?,
            tgm: f.mix.iter().map(|x| v(x)).collect::<Result<_>>()?,
            mixers: lr
                .mixers
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    Ok(LoopMixer {
                        layer: m.layer,
                        norm: norm(&m.norm)?,
                        a: mat(&m.a, c.mixer_rank, sd)?,
                        b: mat(&m.b, sd, c.mixer_rank)?,
                        tg: f.gamma[i].iter().map(|x| v(x)).collect::<Result<_>>()?,
                        tdk: f.dkappa[i].iter().map(|x| v(x)).collect::<Result<_>>()?,
                    })
                })
                .collect::<Result<_>>()?,
        })
    }

    fn rank(&self) -> usize {
        self.mixers.iter().map(|m| m.a.n).chain([self.entry_a.n]).max().unwrap_or(0) as usize
    }

    /// The workspace entry of extra pass `p` into `s.x`, from the anchor and the previous core exit.
    #[allow(clippy::too_many_arguments)]
    fn entry(&self, ops: &Ops, st: &Stream, sp: &Qwen4Spec, s: &mut Scratch, ls: &mut LoopScratch, p: u32, nt: u32) -> Result<()> {
        let (h, stn, eps) = (sp.hidden, sp.hc.streams, super::loop_ref::EPS as f32);
        let (shw, t) = ((h * stn) as usize, nt as usize);
        // cat = [n_s(exit) | n_a(anchor)] per token.
        ops.q4.rms_groups(st, &ls.exit, shw, &self.norm_s, &mut ls.cat, 2 * shw, h, stn, eps, nt)?;
        let rest = ls.cat.len() - shw;
        ops.q4.rms_groups(st, &ls.anchor, shw, &self.norm_a, &mut ls.cat.view_mut(shw, rest)?, 2 * shw, h, stn, eps, nt)?;
        ops.q4.rms_match(st, &ls.cat, 2 * shw, &ls.anchor, shw, &mut ls.shat, shw, h, stn, eps, self.s_hat == SHatMode::MulRefRms, nt)?;
        mm(ops, st, &self.entry_a, &ls.cat, &mut ls.lr, t, &s.zero_ids)?;
        mm(ops, st, &self.entry_b, &ls.lr, &mut ls.delta, t, &s.zero_ids)?;
        ops.q4.rms_match_in_place(st, &mut ls.delta, shw, &ls.anchor, shw, h, stn, eps, nt)?;
        let i = (p - 1) as usize;
        ops.q4.loop_entry(st, &ls.anchor, &ls.shat, &ls.delta, &self.tgs[i], &self.tgm[i], &mut s.x, shw, t * shw)
    }

    /// Mixer `m` of extra pass `p` on `s.x`, from the previous core exit.
    #[allow(clippy::too_many_arguments)]
    fn mix(&self, m: &LoopMixer, ops: &Ops, st: &Stream, sp: &Qwen4Spec, s: &mut Scratch, ls: &mut LoopScratch, p: u32, nt: u32) -> Result<()> {
        let (h, stn, eps) = (sp.hidden, sp.hc.streams, super::loop_ref::EPS as f32);
        let (shw, t) = ((h * stn) as usize, nt as usize);
        ops.q4.rms_groups(st, &ls.exit, shw, &m.norm, &mut ls.shat, shw, h, stn, eps, nt)?;
        mm(ops, st, &m.a, &ls.shat, &mut ls.lr, t, &s.zero_ids)?;
        mm(ops, st, &m.b, &ls.lr, &mut ls.delta, t, &s.zero_ids)?;
        ops.q4.rms_match_in_place(st, &mut ls.delta, shw, &s.x, shw, h, stn, eps, nt)?;
        let i = (p - 1) as usize;
        ops.q4.loop_mix(st, &mut s.x, &ls.delta, &m.tdk[i], &m.tg[i], shw, t * shw)
    }
}

/// Per-launch buffers of the loop (`[tmax][...]`): the anchor (streams after the prelude), the
/// previous pass's core exit (both copied at a core-start visit's input), the entry's concatenated norms, the low-rank row, the rescaled delta and `ŝ` (also the
/// mixers' normalised input).
struct LoopScratch {
    anchor: DeviceBuffer<f32>,
    exit: DeviceBuffer<f32>,
    cat: DeviceBuffer<f32>,
    lr: DeviceBuffer<f32>,
    delta: DeviceBuffer<f32>,
    shat: DeviceBuffer<f32>,
}

/// Q4-24 diagnostics: the host table reads of [`Session::prepare`] (embedding and PLE rows, from the weight files through the
/// page cache) since the last [`take_host_rows`]: calls, total and longest nanoseconds (process-wide: one engine per process).
static HOST_ROWS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Q4-24: the host table reads since the last call (calls, total ms, longest ms), counted from zero again.
pub fn take_host_rows() -> (u64, f64, f64) {
    let [n, ns, max] = HOST_ROWS.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    (n, ns as f64 / 1e6, max as f64 / 1e6)
}

/// The host tables' files mapped (`ASTRAL_Q4_ROW_MAP=1`): a decode round's few rows are copied without system calls.
struct RowMaps {
    maps: Vec<astral_gpu::FileMap>,
    /// Which map the embedding table and each part of the PLE table is in, its first byte there and its length.
    emb: (usize, usize, usize),
    parts: Vec<(usize, usize, usize)>,
}

impl RowMaps {
    fn new(w: &Weights) -> Result<Self> {
        let (mut maps, mut shards) = (Vec::new(), Vec::new());
        let mut at = |l: &TensorLoc| -> Result<(usize, usize, usize)> {
            let (shard, f) = w.set.file_of(l)?;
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
        let emb = at(&w.set.locate(&format!("{PREFIX}embed_tokens.weight")).ok_or_else(|| bad("no embed_tokens".into()))?)?;
        let ple = w.layers.iter().find_map(|l| l.ple.as_ref());
        let parts = ple.map_or(Ok(Vec::new()), |p| p.parts.iter().map(&mut at).collect::<Result<Vec<_>>>())?;
        Ok(Self { maps, emb, parts })
    }

    fn row(&self, (map, first, len): (usize, usize, usize), start: usize, n: usize) -> Option<&[u8]> {
        if start.checked_add(n)? > len {
            return None;
        }
        self.maps.get(map)?.get(first + start..first + start + n)
    }
}

/// KV-2: a prefill as its launches ([`Session::prefill_start`]).
pub struct PrefillRun {
    tokens: Vec<u32>,
    marks: Vec<usize>,
    /// Where each launch ends; the next one; the next mark.
    ends: Vec<usize>,
    at: usize,
    next: usize,
    /// The boundary it began at.
    start: usize,
    need: Option<usize>,
    last: bool,
    nl0: bool,
}

impl PrefillRun {
    /// Plans a prefill of `tokens` with `marks` in launches of `tmax` starting at position `start`.
    pub fn plan(tokens: &[u32], marks: &[usize], tmax: usize, start: usize) -> Result<Self> {
        if tokens.is_empty() {
            return Err(bad("empty prompt".into()));
        }
        if tmax == 0 {
            return Err(bad("zero tmax".into()));
        }
        let n = marks.len();
        if marks.windows(2).any(|w| w[0] >= w[1]) || marks.iter().enumerate().any(|(i, &m)| m == 0 || m >= tokens.len() || (m % tmax != 0 && i + 1 < n)) {
            return Err(bad(format!("marks {marks:?} for a prefill of {} tokens in launches of {tmax}", tokens.len())));
        }
        let split = marks.last().copied().filter(|m| m % tmax != 0).unwrap_or(tokens.len());
        let ends = tokens[..split].chunks(tmax).chain(tokens[split..].chunks(tmax)).scan(0, |at, c| {
            *at += c.len();
            Some(*at)
        });
        Ok(PrefillRun { ends: ends.collect(), tokens: tokens.to_vec(), marks: marks.to_vec(), at: 0, next: 0, start, need: None, last: false, nl0: false })
    }

    pub fn is_done(&self) -> bool {
        self.at == self.ends.len()
    }

    /// Tokens of this run already prefilled.
    pub fn done(&self) -> usize {
        if self.at == 0 {
            0
        } else {
            self.ends[self.at - 1]
        }
    }

    /// Advances the run cursor by one launch and returns `Some(o)` when it ended at mark `o`.
    pub fn advance(&mut self) -> Result<Option<usize>> {
        let Some(&to) = self.ends.get(self.at) else { return Err(bad("a launch past the prefill's end".into())) };
        self.at += 1;
        if self.marks.get(self.next) == Some(&to) {
            self.next += 1;
            return Ok(Some(to));
        }
        Ok(None)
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
    prefetch: Option<Vec<u32>>,
    staged: Option<Staged>,
    /// Q4-21 (`ASTRAL_Q4_DFEED_TAIL=1`): a prefill feeds the DFlash2 draft only the window + block rows before each stop (a mark
    /// or its end): a proposal there or later reads no older row ([`Self::prefill_chunks`]).
    dfeed_tail: bool,
    dfeed_skip: bool,
    /// Q4-21: rows at the start of the launch the draft is not fed (DFEED_TAIL: only the window + block rows before a stop).
    dfeed_first: usize,
    /// Q4-21 (`ASTRAL_Q4_PF_PIN=1`, with PF_OVERLAP): page-locked copies of the staged embedding and PLE rows (`tmax` rows each).
    pf_pin: Option<(PinnedBuffer<u16>, PinnedBuffer<u8>)>,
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
    /// The open step's tokens (anchor, drafts).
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
    resets: u64,
    /// Runs begun so far on this session, by whichever state.
    runs: u64,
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
        if std::env::var_os("ASTRAL_SHARED_ROWS").is_none() {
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
        let qkvw = ((2 * s.gdn.key_heads + s.gdn.value_heads) * s.gdn.key_dim) as usize;
        let q = &s.qsa;
        let (heads, kvh, hd, ih, idim) = (q.heads as usize, q.kv_heads as usize, q.head_dim as usize, q.index_heads as usize, q.index_head_dim as usize);
        let qrow = (2 * heads + 2 * kvh) * hd + (ih + 1) * idim;
        let (k, ex, inter, si) = (s.moe.top_k as usize, s.moe.experts as usize, s.moe.inter as usize, s.moe.shared_inter as usize);
        let e = s.ple.embed_dim as usize;
        let nbmax = (capacity / c) as usize;
        let ring = indexer_ring_rows(u64::from(capacity), tmax as u64, u64::from(c)) as usize;
        let score_rows = indexer_score_rows(tmax as u64, nbmax as u64, score_bytes) as usize;
        let kb = q.block_topk() as usize;
        let hist = ((s.ple.conv_kernel - 1) * s.ple.dilation) as usize;
        // Q4-17b (default f16): ASTRAL_Q4_KV=fp8 keeps the trunk's QSA K / V in FP8 E4M3 (see QsaKv).
        let kv8 = match std::env::var("ASTRAL_Q4_KV").as_deref() {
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
                LayerKind::Gdn => gdn[v.state_slot as usize] = Some(MixState::Gdn { conv: z(3 * qkvw)?, ssm: z(vh * dv * dv)? }),
                LayerKind::Qsa => qsa[v.state_slot as usize] = Some(MixState::Qsa { kv: QsaKv::new(ctx, capacity as usize, kvh, hd, kv8)?, raw: z(ring * idim)?, bkeys: z(nbmax * idim)? }),
            }
            if v.ple_inject {
                ple_conv.push(z(hist * sh)?);
            }
        }
        // check() guarantees every slot has exactly one owner.
        let (gdn, qsa): (Vec<MixState>, Vec<MixState>) = (gdn.into_iter().flatten().collect(), qsa.into_iter().flatten().collect());
        let t = tmax;
        let flag = |name: &str| -> Result<bool> {
            match std::env::var(name).as_deref() {
                Err(_) | Ok("0") => Ok(false),
                Ok("1") => Ok(true),
                Ok(v) => Err(bad(format!("{name}={v} (0 or 1)"))),
            }
        };
        let flag_on = |name: &str| -> Result<bool> {
            match std::env::var(name).as_deref() {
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
        let norep = p1_moe && std::env::var_os("ASTRAL_Q4_MOE_NOREP").is_some_and(|v| v == "1");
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
                    qx: QAct::with_f16(ctx, h as u32, (if norep { t } else { t * k }) as u32)?,
                    qa: QAct::with_f16(ctx, inter as u32, (t * k) as u32)?,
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
        let gdn_g = (
            z(t * (qkvw + vh * dv))?,
            z(t * 2 * vh)?,
            z(t * qkvw)?,
            z(t * vh)?,
            z(t * vh)?,
            z(t * vh * dv)?,
            // M4-A2: only the opt-in two-pass delta rule (ASTRAL_GDN_TWOPASS) uses this scratch.
            z(if std::env::var_os("ASTRAL_GDN_TWOPASS").is_some() { gdn_scratch(t as u32, vh as u32) } else { 0 })?,
            z(t * vh * dv)?,
        );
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
            hc_min: match std::env::var("ASTRAL_Q4_HC_MMA_MIN").ok().as_deref() {
                None => 16,
                Some(v) => match v.parse::<u32>() {
                    Ok(m) if (1..=16).contains(&m) => m,
                    _ => return Err(bad(format!("ASTRAL_Q4_HC_MMA_MIN={v} (1 to 16)"))),
                },
            },
            hc_fuse,
            hc_irms: flag("ASTRAL_Q4_HC_IRMS")?,
            n_ready: false,
            hc_lazy: flag("ASTRAL_Q4_HC_LAZY")?,
            preq: flag("ASTRAL_Q4_PREQ")?,
            rec_direct: flag("ASTRAL_Q4_REC_DIRECT")?,
            norep1: flag("ASTRAL_Q4_NOREP1")?,
            iq_swq: flag("ASTRAL_Q4_IQ_SWQ")?,
            comb_inj: flag("ASTRAL_Q4_COMB_INJ")?,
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
            xb: if flag("ASTRAL_Q4_PF_BF16S")? || flag("ASTRAL_Q4_PF_F16S")? { Some(DeviceBuffer::zeroed(ctx, t * sh)?) } else { None },
            xbf: false,
            y16: match (flag("ASTRAL_Q4_PF_Y16")?, flag("ASTRAL_Q4_PF_F16S")?) {
                (true, false) => return Err(bad("ASTRAL_Q4_PF_Y16=1 needs ASTRAL_Q4_PF_F16S=1".to_string())),
                (y, _) => y,
            },
            y16_now: false,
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
            gdn_scratch: gdn_g.6,
            gn: gdn_g.7,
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
        let pf_overlap = std::env::var_os("ASTRAL_Q4_PF_OVERLAP").is_some_and(|v| v == "1");
        let pf_pin = match pf_overlap && std::env::var_os("ASTRAL_Q4_PF_PIN").is_some_and(|v| v == "1") {
            true => Some((PinnedBuffer::zeroed(ctx, sc.tmax * s.hidden as usize)?, PinnedBuffer::zeroed(ctx, sc.tmax * s.ple.embed_dim as usize)?)),
            false => None,
        };
        let pin = SessionPin {
            emb: PinnedBuffer::zeroed(ctx, sc.tmax * s.hidden as usize)?,
            ple: PinnedBuffer::zeroed(ctx, sc.tmax * s.ple.embed_dim as usize)?,
            pos: PinnedBuffer::zeroed(ctx, sc.tmax.div_ceil(SPARSE_ROWS))?,
            choice: PinnedBuffer::zeroed(ctx, lmax)?,
        };
        // LQ-PW05 (PASS, v3.0.219): partly accepted steps are kept state-only by default; ASTRAL_STATE_COMMIT=0 replays.
        let commit_mode = match std::env::var("ASTRAL_STATE_COMMIT").ok().as_deref() {
            None | Some("1") => CommitMode::StateOnly,
            Some("0") => CommitMode::Replay,
            Some(v) => return Err(bad(format!("ASTRAL_STATE_COMMIT={v} (0 or 1)"))),
        };
        let gpu_greedy = match std::env::var("ASTRAL_GPU_GREEDY").ok().as_deref() {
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
            prefetch: None,
            staged: None,
            dfeed_tail: std::env::var_os("ASTRAL_Q4_DFEED_TAIL").is_some_and(|v| v == "1"),
            dfeed_skip: false,
            dfeed_first: 0,
            pf_pin,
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
            resets: 0,
            runs: 0,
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

    /// Q4-18: copies the in-place state at the committed boundary into `ck` (its buffers allocated on first use).
    pub fn checkpoint(&mut self, ck: &mut Option<Checkpoint>) -> Result<()> {
        self.checkpoint_on(ck, true)
    }

    /// Q4-21: [`Session::checkpoint`] with the copies only queued on the session's stream (`sync` false): later work on the
    /// stream runs after them; another stream must wait for an event recorded after this.
    fn checkpoint_on(&mut self, ck: &mut Option<Checkpoint>, sync: bool) -> Result<()> {
        self.usable()?;
        if self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() {
            return Err(bad("checkpoint: an open step, an MTP draft or a looped plan".into()));
        }
        self.settle()?;
        if ck.is_none()
            && let Some(c) = self.pooled_checkpoint()?
        {
            *ck = Some(c);
        }
        if ck.is_none() {
            let z = |b: &DeviceBuffer<f32>| DeviceBuffer::<f32>::zeroed(&self.ctx, b.len());
            let mut gdn = Vec::with_capacity(self.gdn.len());
            for m in &self.gdn {
                let MixState::Gdn { conv, ssm } = m else {
                    return Err(bad("a QSA state among the GDN slots".into()));
                };
                gdn.push((z(conv)?, z(ssm)?));
            }
            let ple_conv = self.ple_conv.iter().map(z).collect::<Result<Vec<_>>>()?;
            let q = &self.w.spec.qsa;
            let tail = (q.compress as usize - 1) * q.index_head_dim as usize;
            let raw_tail = self.qsa.iter().map(|_| DeviceBuffer::<f32>::zeroed(&self.ctx, tail)).collect::<Result<Vec<_>>>()?;
            *ck = Some(Checkpoint { pos: 0, resets: 0, gdn, raw_tail, ple_conv, ple_history: Vec::new(), draft: Vec::new() });
        }
        let c = ck.as_mut().expect("allocated above");
        let Session { gdn, qsa, w, ple_conv, ple_history, stream, draft, ctx, pos, resets, .. } = self;
        let (cmp, idim) = (w.spec.qsa.compress as usize, w.spec.qsa.index_head_dim as usize);
        let open = *pos as usize % cmp;
        for (m, t) in qsa.iter().zip(&mut c.raw_tail) {
            let MixState::Qsa { raw, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            let ring = raw.len() / idim;
            for j in 0..open {
                let p = *pos as usize - open + j;
                t.copy_range_from_async(j * idim, raw, (p % ring) * idim, idim, stream)?;
            }
        }
        for (m, (c2, s2)) in gdn.iter().zip(&mut c.gdn) {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            c2.copy_from_device_async(conv, stream)?;
            s2.copy_from_device_async(ssm, stream)?;
        }
        for (c2, p) in c.ple_conv.iter_mut().zip(ple_conv.iter()) {
            c2.copy_from_device_async(p, stream)?;
        }
        match draft.as_ref() {
            Some(d) => d.save_ring(ctx, stream, &mut c.draft)?,
            None => c.draft.clear(),
        }
        if sync {
            stream.synchronize()?;
        }
        c.ple_history.clone_from(ple_history);
        (c.pos, c.resets) = (*pos, *resets);
        Ok(())
    }

    /// Q4-18: back to `ck`'s boundary, which the session has run past without a reset since.
    pub fn rewind(&mut self, ck: &Checkpoint) -> Result<()> {
        self.usable()?;
        if self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() {
            return Err(bad("rewind: an open step, an MTP draft or a looped plan".into()));
        }
        if ck.resets != self.resets
            || u64::from(ck.pos) > self.committed()
            || ck.gdn.len() != self.gdn.len()
            || ck.raw_tail.len() != self.qsa.len()
            || ck.ple_conv.len() != self.ple_conv.len()
            || ck.draft.is_empty() != self.draft.is_none()
        {
            return Err(bad(format!("rewind to {} from {}: not this session's run", ck.pos, self.committed())));
        }
        self.load_checkpoint(ck)
    }

    /// Q4-18 / Q4-23: the in-place state of `ck` loaded (the caller checked that the QSA rows below its boundary are its run's).
    fn load_checkpoint(&mut self, ck: &Checkpoint) -> Result<()> {
        self.poisoned = true;
        self.forget_kept();
        if let Some(d) = self.draft.as_mut() {
            d.drop_bank();
        }
        for (m, (c2, s2)) in self.gdn.iter_mut().zip(&ck.gdn) {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            conv.copy_from_device_async(c2, &self.stream)?;
            ssm.copy_from_device_async(s2, &self.stream)?;
        }
        let (cmp, idim) = (self.w.spec.qsa.compress as usize, self.w.spec.qsa.index_head_dim as usize);
        let open = ck.pos as usize % cmp;
        for (m, t) in self.qsa.iter_mut().zip(&ck.raw_tail) {
            let MixState::Qsa { raw, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            let ring = raw.len() / idim;
            for j in 0..open {
                let p = ck.pos as usize - open + j;
                raw.copy_range_from_async((p % ring) * idim, t, j * idim, idim, &self.stream)?;
            }
        }
        for (p, c2) in self.ple_conv.iter_mut().zip(&ck.ple_conv) {
            p.copy_from_device_async(c2, &self.stream)?;
        }
        if let Some(d) = self.draft.as_mut() {
            d.load_ring(&self.stream, &ck.draft)?;
        }
        self.stream.synchronize()?;
        self.ple_history.clone_from(&ck.ple_history);
        self.pos = ck.pos;
        self.txn.reset();
        self.txn.advance(u64::from(ck.pos)).map_err(txn_err)?;
        self.pending.clear();
        self.poisoned = false;
        Ok(())
    }

    /// Q4-23: device bytes [`Session::park`] takes for `n` tokens and the prompt-end checkpoint a parked conversation keeps
    /// beside it (the draft's ring at its own size, [`GpuDraft::ring_bytes`]).
    pub fn park_bytes(&self, n: usize) -> usize {
        let q = &self.w.spec.qsa;
        let (cmp, idim) = (q.compress as usize, q.index_head_dim as usize);
        let cap = (self.capacity as usize).max(1);
        let rows: usize = self
            .qsa
            .iter()
            .map(|m| match m {
                MixState::Qsa { kv, bkeys, .. } => kv.bytes() / cap * n.max(1) + 4 * (n.div_ceil(cmp) * idim).min(bkeys.len()).max(1),
                MixState::Gdn { .. } => 0,
            })
            .sum();
        let fixed: usize = self
            .gdn
            .iter()
            .map(|m| match m {
                MixState::Gdn { conv, ssm } => conv.bytes() + ssm.bytes(),
                MixState::Qsa { .. } => 0,
            })
            .sum::<usize>()
            + self.ple_conv.iter().map(DeviceBuffer::bytes).sum::<usize>()
            + self.qsa.len() * 4 * (cmp - 1) * idim
            + self.draft.as_ref().map_or(0, GpuDraft::ring_bytes);
        rows + 2 * fixed
    }

    /// Device bytes free now (`cuMemGetInfo`), for [`Session::park`]'s admission.
    pub fn device_free(&self) -> Result<usize> {
        Ok(self.ctx.mem_info()?.0)
    }

    /// Q4-23 (`ASTRAL_Q4_PARK`): the state at the committed boundary copied to device buffers of its own: the QSA K / V rows and
    /// indexer block keys below the boundary and a [`Checkpoint`] of the rest. Another conversation can then run on the session
    /// (a reset included) and this one come back by [`Session::unpark`] without a prefill, bit for bit.
    pub fn park(&mut self) -> Result<Parked> {
        let mut ck = None;
        self.checkpoint(&mut ck)?;
        let ck = ck.ok_or_else(|| bad("park: no checkpoint".into()))?;
        let n = ck.pos as usize;
        let q = &self.w.spec.qsa;
        let (kvh, hd, cmp, idim) = (q.kv_heads as usize, q.head_dim as usize, q.compress as usize, q.index_head_dim as usize);
        let (mut kv, mut bkeys) = (Vec::with_capacity(self.qsa.len()), Vec::with_capacity(self.qsa.len()));
        for m in &self.qsa {
            let MixState::Qsa { kv: src, bkeys: bk, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            let mut d = QsaKv::new(&self.ctx, n.max(1), kvh, hd, matches!(src, QsaKv::Fp8 { .. }))?;
            d.copy_rows(src, 0, 0, n, kvh, hd, &self.stream)?;
            let nb = (n.div_ceil(cmp) * idim).min(bk.len());
            let mut b = DeviceBuffer::<f32>::zeroed(&self.ctx, nb.max(1))?;
            b.copy_range_from_async(0, bk, 0, nb, &self.stream)?;
            kv.push(d);
            bkeys.push(b);
        }
        self.stream.synchronize()?;
        Ok(Parked { ck, kv, bkeys })
    }

    /// Q4-23: back to a parked state (see [`Session::park`]); the checkpoints taken on this session before are void after it
    /// (their QSA rows are gone) except `also`, a checkpoint of the parked run below its boundary, which is valid again (one of
    /// another run stays void).
    pub fn unpark(&mut self, p: &Parked, also: Option<&mut Checkpoint>) -> Result<()> {
        if self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() {
            return Err(bad("unpark: an open step, an MTP draft or a looped plan".into()));
        }
        let n = p.ck.pos as usize;
        if n > self.capacity as usize || p.kv.len() != self.qsa.len() || p.ck.gdn.len() != self.gdn.len() || p.ck.ple_conv.len() != self.ple_conv.len() || p.ck.draft.is_empty() != self.draft.is_none()
        {
            return Err(bad(format!("unpark at {n}: not this session's state")));
        }
        let q = &self.w.spec.qsa;
        let (kvh, hd) = (q.kv_heads as usize, q.head_dim as usize);
        // A failure part-way leaves the session poisoned (reset() clears it).
        self.poisoned = true;
        for (m, (d, b)) in self.qsa.iter_mut().zip(p.kv.iter().zip(&p.bkeys)) {
            let MixState::Qsa { kv, bkeys, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            kv.copy_rows(d, 0, 0, n, kvh, hd, &self.stream)?;
            let nb = b.len().min(bkeys.len());
            bkeys.copy_range_from_async(0, b, 0, nb, &self.stream)?;
        }
        self.poisoned = false;
        self.load_checkpoint(&p.ck)?;
        self.new_run();
        if let Some(c) = also.filter(|c| c.resets == p.ck.resets) {
            if c.pos > p.ck.pos {
                return Err(bad(format!("unpark: a checkpoint at {} past the parked boundary {}", c.pos, p.ck.pos)));
            }
            c.resets = self.resets;
        }
        Ok(())
    }

    /// Q4-24 (`ASTRAL_Q4_HOST_PARK`): `p` and its conversation's prompt-end checkpoint `chain` copied into host extents of `hs` on `copy`
    /// (asynchronous: the caller keeps `p` and `chain` alive and waits on `copy` before it reads the copy or drops them).
    /// None when `hs` has no room (nothing is held then); `grow`: new host chunks may be taken for it now.
    pub fn park_to_host(&self, p: &Parked, chain: Option<&Checkpoint>, hs: &mut HostStore, copy: &Stream, grow: bool) -> Result<Option<HostParked>> {
        let layers: Vec<(&QsaKv, &DeviceBuffer<f32>)> = p.kv.iter().zip(&p.bkeys).collect();
        // The copies start after the work queued so far on the session's stream (which wrote `p` and `chain`).
        let ready = Event::new_untimed(&self.ctx)?;
        ready.record(&self.stream)?;
        copy.wait_event(&ready)?;
        let mut t = ToHost { hs, st: copy, got: Vec::new(), grow, later: None };
        match t.state(&p.ck, &layers, &self.w.spec.qsa, chain) {
            Ok(Some(h)) => Ok(Some(h)),
            r => {
                t.undo();
                r
            }
        }
    }

    /// Q4-24: [`Session::park`] straight into host extents of `hs` (when the device cannot hold the parked copy): returns once
    /// the copies are done. None when `hs` has no room.
    pub fn park_host_direct(&mut self, chain: Option<&Checkpoint>, hs: &mut HostStore) -> Result<Option<HostParked>> {
        let mut ck = None;
        self.checkpoint(&mut ck)?;
        let ck = ck.ok_or_else(|| bad("park: no checkpoint".into()))?;
        let mut layers = Vec::with_capacity(self.qsa.len());
        for m in &self.qsa {
            let MixState::Qsa { kv, bkeys, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            layers.push((kv, bkeys));
        }
        let mut t = ToHost { hs, st: &self.stream, got: Vec::new(), grow: true, later: None };
        let r = t.state(&ck, &layers, &self.w.spec.qsa, chain);
        // The copies read the live state and `ck`, which goes at the end of this call.
        let w = self.stream.synchronize();
        match (r, w) {
            (Ok(Some(h)), Ok(())) => Ok(Some(h)),
            (r, w) => {
                t.undo();
                w?;
                r
            }
        }
    }

    /// Q4-24: back to a host-parked state, as [`Session::unpark`]: the K / V rows, block keys, GDN states, QSA raw tails, PLE
    /// conv buffers and draft context ring go straight from host memory into the session's live buffers, and `h`'s prompt-end
    /// checkpoint (when present) into a new device checkpoint in `chain` (None when `h` has none). Returns once done (also after
    /// a failure); `h` can be released then.
    pub fn unpark_host(&mut self, h: &HostParked, hs: &HostStore, chain: &mut Option<Checkpoint>) -> Result<()> {
        let r = self.unpark_host_copies(h, hs, chain);
        // The copies read `h`'s host memory: they end before the caller can give it back.
        let w = self.stream.synchronize();
        r.and(w)
    }

    /// Lengths of [`Checkpoint::parts`] for this session's live state, without allocating GPU buffers.
    fn live_checkpoint_lens(&self) -> Result<Vec<usize>> {
        let q = &self.w.spec.qsa;
        let tail = (q.compress as usize - 1) * q.index_head_dim as usize;
        let mut lens = Vec::with_capacity(2 * self.gdn.len() + self.qsa.len() + self.ple_conv.len() + self.draft.as_ref().map_or(0, |d| d.ring_shape().0));
        for m in &self.gdn {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            lens.push(conv.len());
            lens.push(ssm.len());
        }
        for m in &self.qsa {
            if !matches!(m, MixState::Qsa { .. }) {
                return Err(bad("a GDN state among the QSA slots".into()));
            }
            lens.push(tail);
        }
        lens.extend(self.ple_conv.iter().map(DeviceBuffer::len));
        if let Some(d) = &self.draft {
            lens.extend(d.ring_lens());
        }
        Ok(lens)
    }

    /// Allocates an empty, shape-matched [`Checkpoint`] from the block pool when available, else standalone device buffers.
    fn alloc_empty_checkpoint(&self) -> Result<Checkpoint> {
        if let Some(c) = self.pooled_checkpoint()? {
            return Ok(c);
        }
        let z = |b: &DeviceBuffer<f32>| DeviceBuffer::<f32>::zeroed(&self.ctx, b.len());
        let mut gdn = Vec::with_capacity(self.gdn.len());
        for m in &self.gdn {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            gdn.push((z(conv)?, z(ssm)?));
        }
        let ple_conv = self.ple_conv.iter().map(z).collect::<Result<Vec<_>>>()?;
        let q = &self.w.spec.qsa;
        let tail = (q.compress as usize - 1) * q.index_head_dim as usize;
        let raw_tail = self.qsa.iter().map(|_| DeviceBuffer::<f32>::zeroed(&self.ctx, tail)).collect::<Result<Vec<_>>>()?;
        let draft = match &self.draft {
            Some(d) => d.ring_lens().map(|len| DeviceBuffer::<f32>::zeroed(&self.ctx, len)).collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        Ok(Checkpoint { pos: 0, resets: 0, gdn, raw_tail, ple_conv, ple_history: Vec::new(), draft })
    }

    fn unpark_host_copies(&mut self, h: &HostParked, hs: &HostStore, chain: &mut Option<Checkpoint>) -> Result<()> {
        if self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() {
            return Err(bad("unpark: an open step, an MTP draft or a looped plan".into()));
        }
        let n = h.ck.pos as usize;
        let q = &self.w.spec.qsa;
        let (kvh, hd, cmp, idim) = (q.kv_heads as usize, q.head_dim as usize, q.compress as usize, q.index_head_dim as usize);
        if n > self.capacity as usize || h.kv.len() != self.qsa.len() || h.bkeys.len() != self.qsa.len() {
            return Err(bad(format!("unpark at {n}: not this session's state")));
        }
        let lens = self.live_checkpoint_lens()?;
        if !same_shape_lens(&h.ck, &lens) || h.own_chain().is_some_and(|c| !same_shape_lens(c, &lens) || c.pos > h.ck.pos) {
            return Err(bad(format!("unpark at {n}: not this session's state")));
        }
        let (e, s) = (n * kvh * hd, n * kvh);
        for (m, (parts, b)) in self.qsa.iter().zip(h.kv.iter().zip(&h.bkeys)) {
            let MixState::Qsa { kv, bkeys, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            match (kv, parts.as_slice()) {
                (QsaKv::F16 { .. }, [a, b2]) if a.elems == e && b2.elems == e => {}
                (QsaKv::Fp8 { .. }, [a, b2, c, d]) if a.elems == e && b2.elems == e && c.elems == s && d.elems == s => {}
                (QsaKv::F16 { .. }, [_, _]) | (QsaKv::Fp8 { .. }, [_, _, _, _]) => {
                    return Err(bad(format!("unpark at {n}: not this session's state")));
                }
                _ => return Err(bad("host K / V parts of another kind".into())),
            }
            if b.elems > bkeys.len() {
                return Err(bad(format!("host part of {} elements for {}", b.elems, bkeys.len())));
            }
        }
        if !self.reserve_rows(n)? {
            return Err(bad(format!("unpark at {n}: the block pool has no room")));
        }
        let chain_ck = if h.own_chain().is_some() { Some(self.alloc_empty_checkpoint()?) } else { None };
        // A failure part-way leaves the session poisoned (reset() clears it).
        self.poisoned = true;
        self.forget_kept();
        if let Some(d) = self.draft.as_mut() {
            d.drop_bank();
        }
        for (m, (parts, b)) in self.qsa.iter_mut().zip(h.kv.iter().zip(&h.bkeys)) {
            let MixState::Qsa { kv, bkeys, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            match (kv, parts.as_slice()) {
                (QsaKv::F16 { kc, vc }, [a, b2]) => {
                    from_host(kc, a, e, hs, &self.stream)?;
                    from_host(vc, b2, e, hs, &self.stream)?;
                }
                (QsaKv::Fp8 { kc, vc, ks, vs }, [a, b2, c, d]) => {
                    from_host(kc, a, e, hs, &self.stream)?;
                    from_host(vc, b2, e, hs, &self.stream)?;
                    from_host(ks, c, s, hs, &self.stream)?;
                    from_host(vs, d, s, hs, &self.stream)?;
                }
                _ => return Err(bad("host K / V parts of another kind".into())),
            }
            let nb = b.elems.min(bkeys.len());
            from_host(bkeys, b, nb, hs, &self.stream)?;
        }
        let mut parts = h.ck.parts.iter();
        let other = || bad(format!("unpark at {n}: not this session's state"));
        for m in &mut self.gdn {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            let (cn, sn) = (conv.len(), ssm.len());
            from_host(conv, parts.next().ok_or_else(other)?, cn, hs, &self.stream)?;
            from_host(ssm, parts.next().ok_or_else(other)?, sn, hs, &self.stream)?;
        }
        for m in &mut self.qsa {
            let MixState::Qsa { raw, .. } = m else {
                return Err(bad("a GDN state among the QSA slots".into()));
            };
            let p = parts.next().ok_or_else(other)?;
            let ring = raw.len() / idim;
            for (dst_off, src_off, elems) in raw_tail_scatter_ops(h.ck.pos, cmp, idim, ring, p.e.off) {
                raw.copy_range_from_host_async(dst_off, hs.mem(p.e.chunk)?, src_off, elems, &self.stream)?;
            }
        }
        for b in &mut self.ple_conv {
            let bn = b.len();
            from_host(b, parts.next().ok_or_else(other)?, bn, hs, &self.stream)?;
        }
        if let Some(d) = self.draft.as_mut() {
            let draft_parts: Vec<(Extent, usize)> = parts.by_ref().map(|p| (p.e, p.elems)).collect();
            d.load_ring_from_host(&self.stream, hs, &draft_parts)?;
        }
        self.ple_history.clone_from(&h.ck.ple_history);
        self.pos = h.ck.pos;
        self.txn.reset();
        self.txn.advance(u64::from(h.ck.pos)).map_err(txn_err)?;
        self.pending.clear();
        self.poisoned = false;
        self.new_run();
        *chain = match (chain_ck, h.own_chain()) {
            (Some(mut ck), Some(c)) => {
                ck_from_host(&mut ck, c, hs, &self.stream)?;
                ck.resets = self.resets;
                Some(ck)
            }
            _ => None,
        };
        Ok(())
    }

    /// Q4-18 / KV-1: the state starts a run of its own: checkpoints of other runs do not match it from here.
    fn new_run(&mut self) {
        self.runs += 1;
        self.resets = self.runs;
    }

    /// KV-1 (`ASTRAL_Q4_KVPOOL`): from now on conversations' states live in `bytes` of device memory shared block by block, at most
    /// `max` of them at a time. Call it after the draft is attached (without a ring of its own) and before the first token: the
    /// session's fixed state buffers are freed first, then the pool is made.
    pub fn enable_pool(&mut self, bytes: usize, max: usize) -> Result<()> {
        if self.pos != 0 || self.txn.committed() != 0 || self.txn.open_step().is_some() || self.mtp.is_some() || self.lw.is_some() || self.kvp.is_some() || max < 2 {
            return Err(bad("the block pool: before the first token, once, on the trunk plan without an MTP draft, for at least 2 states".into()));
        }
        let granule = astral_gpu::VirtualRange::granularity(&self.ctx)?;
        let q = &self.w.spec.qsa;
        let (kvh, hd, cap) = (q.kv_heads as usize, q.head_dim as usize, self.capacity as usize);
        let row = kvh * hd * if self.kv8 { 1 } else { 2 };
        let Some(MixState::Qsa { raw, bkeys, .. }) = self.qsa.first() else { return Err(bad("the block pool: a plan without QSA layers".into())) };
        let mut shape = SlotShape {
            row,
            region: (cap * row).div_ceil(granule),
            layers: self.qsa.len(),
            fp8: self.kv8,
            kv: cap * kvh * hd,
            scales: cap * kvh,
            raw: raw.len(),
            bkeys: bkeys.len(),
            gdn: self
                .gdn
                .iter()
                .map(|m| match m {
                    MixState::Gdn { conv, ssm } => Ok((conv.len(), ssm.len())),
                    MixState::Qsa { .. } => Err(bad("a QSA state among the GDN slots".into())),
                })
                .collect::<Result<_>>()?,
            ple: self.ple_conv.iter().map(DeviceBuffer::len).collect(),
            ring: self.draft.as_ref().map_or((0, 0), GpuDraft::ring_shape),
            fixed_blocks: 0,
        };
        shape.fixed_blocks = carved_bytes(&shape.fixed()).div_ceil(granule);
        self.stream.synchronize()?;
        self.clear_graphs();
        self.snap = None;
        (self.gdn, self.qsa, self.ple_conv) = (Vec::new(), Vec::new(), Vec::new());
        let blocks = BlockPool::new(&self.ctx, bytes)?;
        let ck = self.checkpoint_blocks(&shape, granule);
        let full = shape.fixed_at() + shape.fixed_blocks + 2 * ck;
        if blocks.total() < full {
            return Err(bad(format!("a block pool of {} blocks: one conversation at full context takes {full} of {granule} bytes", blocks.total())));
        }
        self.kvp = Some(KvPool { blocks, shape, spare: Default::default(), alive: Arc::new(()), max });
        let sl = self.fresh_state()?.ok_or_else(|| bad("the block pool: no room for the first state".into()))?;
        let StateSlot { gdn, qsa, ple_conv, ple_history, mut ring, pos, txn, resets, execs, mut draft_graph, mem, .. } = sl;
        (self.gdn, self.qsa, self.ple_conv, self.ple_history) = (gdn, qsa, ple_conv, ple_history);
        (self.pos, self.txn, self.resets, self.graph.execs, self.mem) = (pos, txn, resets, execs, Some(mem));
        if let Some(d) = self.draft.as_mut() {
            d.exchange(&mut ring, &mut draft_graph);
        }
        Ok(())
    }

    /// KV-1: whether states live in a block pool.
    pub fn pooled(&self) -> bool {
        self.kvp.is_some()
    }

    /// KV-1: (free bytes, all bytes) of the block pool.
    pub fn pool_bytes(&self) -> (usize, usize) {
        self.kvp.as_ref().map_or((0, 0), |p| (p.blocks.available() * p.blocks.granule(), p.blocks.total() * p.blocks.granule()))
    }

    /// KV-1: device bytes of a checkpoint and of a state's fixed part.
    pub fn pool_fixed(&self) -> (usize, usize) {
        self.kvp.as_ref().map_or((0, 0), |p| {
            let g = p.blocks.granule();
            (self.checkpoint_blocks(&p.shape, g) * g, p.shape.fixed_blocks * g)
        })
    }

    /// KV-2: pool bytes of a conversation that holds `rows` rows, its prompt-end checkpoint included.
    pub fn pool_need(&self, rows: usize) -> usize {
        self.kvp.as_ref().map_or(0, |p| {
            let (sh, g) = (&p.shape, p.blocks.granule());
            (self.checkpoint_blocks(sh, g) + sh.fixed_blocks + 2 * sh.layers * sh.blocks(rows.min(self.capacity as usize), g)) * g
        })
    }

    fn checkpoint_blocks(&self, sh: &SlotShape, granule: usize) -> usize {
        carved_bytes(&self.checkpoint_lens(sh)).div_ceil(granule)
    }

    /// The lengths of [`Checkpoint::parts`], in order.
    fn checkpoint_lens(&self, sh: &SlotShape) -> Vec<usize> {
        let q = &self.w.spec.qsa;
        let tail = (q.compress as usize - 1) * q.index_head_dim as usize;
        let mut v: Vec<usize> = sh.gdn.iter().flat_map(|&(c, s)| [c, s]).collect();
        v.extend(std::iter::repeat_n(tail, sh.layers));
        v.extend(&sh.ple);
        v.extend(std::iter::repeat_n(sh.ring.1, sh.ring.0));
        v
    }

    /// KV-1: an empty checkpoint in blocks of the pool; None without a pool or when it has too few free (the caller then allocates
    /// it on its own).
    fn pooled_checkpoint(&self) -> Result<Option<Checkpoint>> {
        let Some(p) = &self.kvp else { return Ok(None) };
        let lens = self.checkpoint_lens(&p.shape);
        let bytes = carved_bytes(&lens);
        let range = p.blocks.range(bytes)?;
        if !range.map(0, bytes.div_ceil(p.blocks.granule()))? {
            return Ok(None);
        }
        let mut off = 0;
        let mut b = Vec::with_capacity(lens.len());
        for n in lens {
            b.push(DeviceBuffer::<f32>::in_range(&range, off, n)?);
            off += (4 * n).next_multiple_of(256);
        }
        let mut it = b.into_iter();
        let gdn: Vec<_> = (0..p.shape.gdn.len()).filter_map(|_| Some((it.next()?, it.next()?))).collect();
        let raw_tail: Vec<_> = it.by_ref().take(p.shape.layers).collect();
        let ple_conv: Vec<_> = it.by_ref().take(p.shape.ple.len()).collect();
        Ok(Some(Checkpoint { pos: 0, resets: 0, gdn, raw_tail, ple_conv, ple_history: Vec::new(), draft: it.collect() }))
    }

    /// KV-1: a state as after a reset: a spare one or a new one, its fixed part mapped. None when the pool has too few free blocks
    /// or every state is in use.
    pub fn fresh_state(&mut self) -> Result<Option<StateSlot>> {
        let Some(p) = &self.kvp else { return Err(bad("no block pool".into())) };
        let sh = &p.shape;
        if p.blocks.available() < sh.fixed_blocks {
            return Ok(None);
        }
        let spare = p.spare.lock().map_err(|_| bad("spare states poisoned".into()))?.pop();
        let mut sl = match spare {
            Some(s) => s,
            None if Arc::strong_count(&p.alive) > p.max => return Ok(None),
            None => {
                let g = p.blocks.granule();
                let range = p.blocks.range((sh.fixed_at() + sh.fixed_blocks) * g)?;
                let mut off = sh.fixed_at() * g;
                let mut fixed = |n: usize| {
                    let b = DeviceBuffer::<f32>::in_range(&range, off, n);
                    off += (4 * n).next_multiple_of(256);
                    b
                };
                let mut qsa = Vec::with_capacity(sh.layers);
                for l in 0..sh.layers {
                    let (k, v) = (2 * l * sh.region * g, (2 * l + 1) * sh.region * g);
                    let kv = if sh.fp8 {
                        QsaKv::Fp8 { kc: DeviceBuffer::in_range(&range, k, sh.kv)?, vc: DeviceBuffer::in_range(&range, v, sh.kv)?, ks: fixed(sh.scales)?, vs: fixed(sh.scales)? }
                    } else {
                        QsaKv::F16 { kc: DeviceBuffer::in_range(&range, k, sh.kv)?, vc: DeviceBuffer::in_range(&range, v, sh.kv)? }
                    };
                    qsa.push(MixState::Qsa { kv, raw: fixed(sh.raw)?, bkeys: fixed(sh.bkeys)? });
                }
                let gdn = sh.gdn.iter().map(|&(c, s)| -> Result<MixState> { Ok(MixState::Gdn { conv: fixed(c)?, ssm: fixed(s)? }) }).collect::<Result<_>>()?;
                let ple_conv = sh.ple.iter().map(|&n| fixed(n)).collect::<Result<_>>()?;
                let mut half = || (0..sh.ring.0 / 2).map(|_| fixed(sh.ring.1)).collect::<Result<Vec<_>>>();
                let ring = (half()?, half()?);
                StateSlot {
                    gdn,
                    qsa,
                    ple_conv,
                    ple_history: Vec::new(),
                    ring,
                    pos: 0,
                    txn: StateTxn::new(u64::from(self.capacity)),
                    resets: 0,
                    execs: Vec::new(),
                    draft_graph: None,
                    snap_batch: None,
                    staged: None,
                    unmade: Unmade::default(),
                    unfed: Unmade::default(),
                    mem: SlotMem { range, rows: 0, _alive: p.alive.clone() },
                }
            }
        };
        if !sl.mem.range.map(sh.fixed_at(), sh.fixed_blocks)? {
            return Ok(None);
        }
        sl.ple_history = vec![i64::from(self.w.spec.eos[0]); (self.w.spec.ple.ngram - 1) as usize];
        sl.pos = 0;
        sl.txn.reset();
        (sl.unmade, sl.unfed) = (Unmade::default(), Unmade::default());
        self.runs += 1;
        sl.resets = self.runs;
        Ok(Some(sl))
    }

    /// KV-1: runs on `sl` from here; returns the state it ran on, its blocks past the boundary given back. Copies nothing. The
    /// checkpoints of either stay valid for it.
    pub fn swap_state(&mut self, mut sl: StateSlot) -> Result<StateSlot> {
        if self.txn.open_step().is_some() {
            return Err(bad("swap of states with an open step".into()));
        }
        // A state left by a failure is as good as gone: nothing to update.
        if self.poisoned {
            self.forget_kept();
        }
        self.settle()?;
        self.stream.synchronize()?;
        self.trim_rows(self.pos as usize)?;
        self.exchange(&mut sl)?;
        (self.staged, sl.staged) = (None, None);
        self.poisoned = false;
        Ok(sl)
    }

    /// KV-2 (`ASTRAL_Q4_SESSIONS`): runs on `sl` from here, the state it ran on left in `sl` as it is: no wait, no block given back and
    /// nothing copied, so that running conversations can take turns round by round. Work still queued for the old state stays ahead
    /// of the new one's on the session's stream. Refused, with nothing changed, inside a speculative step or after a failure.
    pub fn exchange_state(&mut self, sl: &mut StateSlot) -> Result<()> {
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("exchange of states with an open step".into()));
        }
        self.exchange(sl)
    }

    fn exchange(&mut self, sl: &mut StateSlot) -> Result<()> {
        let Some(mem) = self.mem.as_mut() else { return Err(bad("no block pool".into())) };
        std::mem::swap(mem, &mut sl.mem);
        std::mem::swap(&mut self.gdn, &mut sl.gdn);
        std::mem::swap(&mut self.qsa, &mut sl.qsa);
        std::mem::swap(&mut self.ple_conv, &mut sl.ple_conv);
        std::mem::swap(&mut self.ple_history, &mut sl.ple_history);
        std::mem::swap(&mut self.pos, &mut sl.pos);
        std::mem::swap(&mut self.txn, &mut sl.txn);
        std::mem::swap(&mut self.resets, &mut sl.resets);
        std::mem::swap(&mut self.unmade, &mut sl.unmade);
        std::mem::swap(&mut self.unfed, &mut sl.unfed);
        std::mem::swap(&mut self.graph.execs, &mut sl.execs);
        if let Some(d) = self.draft.as_mut() {
            d.exchange(&mut sl.ring, &mut sl.draft_graph);
        }
        if let Some(s) = self.snap.as_mut() {
            std::mem::swap(&mut s.batch, &mut sl.snap_batch);
        }
        // Rows built ahead are used only for the same tokens after the same history; those already on the device (PF_PIN) sit in
        // the launch buffers every state shares, which the next launch overwrites.
        let ahead = self.staged.take().filter(|s| !s.preloaded);
        self.staged = std::mem::replace(&mut sl.staged, ahead);
        self.pending.clear();
        Ok(())
    }

    /// KV-1: a state no conversation needs: its blocks go back, its addresses and graphs are kept for the next one.
    pub fn release_state(&self, sl: StateSlot) -> Result<()> {
        self.release(sl, true)
    }

    /// KV-2: [`Session::release_state`] without waiting for the GPU: only for a state whose copy to the host, which came after all work on
    /// it, has ended.
    pub fn release_copied(&self, sl: StateSlot) -> Result<()> {
        self.release(sl, false)
    }

    fn release(&self, mut sl: StateSlot, wait: bool) -> Result<()> {
        let Some(p) = &self.kvp else { return Err(bad("no block pool".into())) };
        if wait {
            sl.mem.range.unmap(0, usize::MAX)?;
        } else {
            sl.mem.range.unmap_idle(0, usize::MAX)?;
        }
        sl.mem.rows = 0;
        p.spare.lock().map_err(|_| bad("spare states poisoned".into()))?.push(sl);
        Ok(())
    }

    /// KV-1: the current state's K / V rows are mapped up to this row (all of them without a pool).
    pub fn rows_ready(&self) -> usize {
        self.mem.as_ref().map_or(usize::MAX, |m| m.rows)
    }

    /// KV-1: maps the current state's K / V rows below `rows` (at most the capacity). False, with nothing changed, when the pool has
    /// too few free blocks.
    pub fn reserve_rows(&mut self, rows: usize) -> Result<bool> {
        let (Some(p), Some(m)) = (&self.kvp, self.mem.as_mut()) else { return Ok(true) };
        map_rows(p, m, self.capacity, rows)
    }

    /// KV-2: [`Session::reserve_rows`] for a state the session does not run on.
    pub fn reserve_slot_rows(&self, sl: &mut StateSlot, rows: usize) -> Result<bool> {
        let Some(p) = &self.kvp else { return Err(bad("no block pool".into())) };
        map_rows(p, &mut sl.mem, self.capacity, rows)
    }

    /// KV-1: gives back the current state's K / V blocks that hold no row below `rows`.
    fn trim_rows(&mut self, rows: usize) -> Result<()> {
        let (Some(p), Some(m)) = (&self.kvp, self.mem.as_mut()) else { return Ok(()) };
        let (sh, g) = (&p.shape, p.blocks.granule());
        let (old, new) = (sh.blocks(m.rows, g), sh.blocks(rows, g));
        if new >= old {
            return Ok(());
        }
        m.rows = (new * g / sh.row).min(self.capacity as usize);
        for r in 0..2 * sh.layers {
            m.range.unmap(r * sh.region + new, old - new)?;
        }
        Ok(())
    }

    /// KV-1: `sl` and its conversation's prompt-end checkpoint `chain` copied into host extents of `hs` on `copy`, as
    /// [`Session::park_to_host`] does for a copied state; the caller waits on `copy` before it reads the copy or releases `sl`.
    /// None when `hs` has no room (nothing is held then).
    pub fn slot_to_host(&self, sl: &StateSlot, chain: Option<&Checkpoint>, hs: &mut HostStore, copy: &Stream, grow: bool) -> Result<Option<HostParked>> {
        Ok(self.slot_out(sl, chain, hs, copy, grow, None)?.map(|(h, _)| h))
    }

    /// KV-2: [`Session::slot_to_host`] as a [`HostMove`] on `copy`, nothing queued yet; no host chunk is taken for it. None also when the
    /// checkpoint is outside the block pool.
    pub fn slot_to_host_later(&self, sl: &StateSlot, chain: Option<&Checkpoint>, hs: &mut HostStore, copy: &Stream) -> Result<Option<(HostParked, HostMove)>> {
        if chain.is_some_and(|c| c.parts().any(|b| b.paged().is_none())) {
            return Ok(None);
        }
        let done = Event::new_untimed(&self.ctx)?;
        Ok(self.slot_out(sl, chain, hs, copy, false, Some(VecDeque::new()))?.map(|(h, list)| (h, HostMove { list: list.unwrap_or_default(), to_host: true, done, queued: false })))
    }

    #[allow(clippy::type_complexity)]
    fn slot_out(
        &self,
        sl: &StateSlot,
        chain: Option<&Checkpoint>,
        hs: &mut HostStore,
        copy: &Stream,
        grow: bool,
        later: Option<VecDeque<Piece>>,
    ) -> Result<Option<(HostParked, Option<VecDeque<Piece>>)>> {
        if sl.lacks() {
            return Err(bad("a copy of a state that still lacks updates".into()));
        }
        let mut layers = Vec::with_capacity(sl.qsa.len());
        for m in &sl.qsa {
            let MixState::Qsa { kv, bkeys, .. } = m else { return Err(bad("a GDN state among the QSA slots".into())) };
            layers.push((kv, bkeys));
        }
        // The copies start after the work queued so far on the session's stream (which wrote `sl` and `chain`).
        let ready = Event::new_untimed(&self.ctx)?;
        ready.record(&self.stream)?;
        copy.wait_event(&ready)?;
        let q = &self.w.spec.qsa;
        let mut t = ToHost { hs, st: copy, got: Vec::new(), grow, later };
        let r = match t.slot_ck(sl, q) {
            Ok(Some(h)) => t.rows(h, &layers, q, chain),
            Ok(None) => Ok(None),
            Err(e) => Err(e),
        };
        match r {
            Ok(Some(h)) => Ok(Some((h, t.later))),
            r => {
                t.undo();
                r.map(|_| None)
            }
        }
    }

    /// KV-2: `h` into `sl`, a state the session does not run on whose rows are mapped past `h`'s boundary, as [`Session::unpark_host`] leaves
    /// it, while others run: a [`HostMove`] and the conversation's prompt-end checkpoint to be, which [`Session::slot_arrived`] completes.
    /// None when the pool has no room for that checkpoint.
    pub fn slot_from_host_later(&self, sl: &StateSlot, h: &HostParked) -> Result<Option<(HostMove, Option<Checkpoint>)>> {
        let q = &self.w.spec.qsa;
        let (kvh, hd, cmp, idim) = (q.kv_heads as usize, q.head_dim as usize, q.compress as usize, q.index_head_dim as usize);
        let n = h.ck.pos as usize;
        let other = || bad(format!("a state at {n} from the host: not this session's"));
        if n > sl.mem.rows || h.kv.len() != sl.qsa.len() || h.bkeys.len() != sl.qsa.len() {
            return Err(other());
        }
        let ck = match h.own_chain() {
            Some(c) => {
                let Some(k) = self.pooled_checkpoint()? else { return Ok(None) };
                if !same_shape(c, &k) || c.pos > h.ck.pos {
                    return Err(other());
                }
                Some(k)
            }
            None => None,
        };
        let mut v = VecDeque::new();
        let (e, s) = (n * kvh * hd, n * kvh);
        let mut whole = |b: &DeviceBuffer<f32>, p: &HostPart, want: usize| if p.elems == want { pieces(&mut v, b, 0, want, p.e, 0) } else { Err(other()) };
        let mut parts = h.ck.parts.iter();
        let mut part = || parts.next().ok_or_else(other);
        for m in &sl.gdn {
            let MixState::Gdn { conv, ssm } = m else { return Err(other()) };
            whole(conv, part()?, conv.len())?;
            whole(ssm, part()?, ssm.len())?;
        }
        let tails = (0..sl.qsa.len()).map(|_| part()).collect::<Result<Vec<_>>>()?;
        for b in sl.ple_conv.iter().chain(&sl.ring.0).chain(&sl.ring.1) {
            whole(b, part()?, b.len())?;
        }
        if part().is_ok() {
            return Err(other());
        }
        if let (Some(k), Some(c)) = (&ck, h.own_chain()) {
            for (b, p) in k.parts().zip(&c.parts) {
                whole(b, p, b.len())?;
            }
        }
        for (m, (kvp, b)) in sl.qsa.iter().zip(h.kv.iter().zip(&h.bkeys)) {
            let MixState::Qsa { kv, bkeys, .. } = m else { return Err(other()) };
            whole(bkeys, b, b.elems.min(bkeys.len()))?;
            if let (QsaKv::Fp8 { ks, vs, .. }, [_, _, c, d]) = (kv, kvp.as_slice()) {
                whole(ks, c, s)?;
                whole(vs, d, s)?;
            }
        }
        let open = n % cmp;
        for (m, p) in sl.qsa.iter().zip(tails) {
            let MixState::Qsa { raw, .. } = m else { return Err(other()) };
            let ring = raw.len() / idim;
            if p.elems != (cmp - 1) * idim {
                return Err(other());
            }
            for j in 0..open {
                pieces(&mut v, raw, ((n - open + j) % ring) * idim, idim, p.e, 4 * j * idim)?;
            }
        }
        for (m, kvp) in sl.qsa.iter().zip(&h.kv) {
            let MixState::Qsa { kv, .. } = m else { return Err(other()) };
            let ok = kvp.iter().take(2).all(|p| p.elems == e);
            match (kv, kvp.as_slice()) {
                (QsaKv::F16 { kc, vc }, [a, b]) if ok => {
                    pieces(&mut v, kc, 0, e, a.e, 0)?;
                    pieces(&mut v, vc, 0, e, b.e, 0)?;
                }
                (QsaKv::Fp8 { kc, vc, .. }, [a, b, _, _]) if ok => {
                    pieces(&mut v, kc, 0, e, a.e, 0)?;
                    pieces(&mut v, vc, 0, e, b.e, 0)?;
                }
                _ => return Err(other()),
            }
        }
        Ok(Some((HostMove { list: v, to_host: false, done: Event::new_untimed(&self.ctx)?, queued: false }, ck)))
    }

    /// KV-2: after the [`HostMove`] of `h` into `sl` finished: the state is at `h`'s boundary, a run of its own, and `ck` its checkpoint.
    pub fn slot_arrived(&mut self, sl: &mut StateSlot, h: &HostParked, ck: &mut Option<Checkpoint>) -> Result<()> {
        self.runs += 1;
        sl.resets = self.runs;
        sl.ple_history.clone_from(&h.ck.ple_history);
        sl.pos = h.ck.pos;
        sl.txn.reset();
        sl.txn.advance(u64::from(h.ck.pos)).map_err(txn_err)?;
        if let (Some(k), Some(c)) = (ck.as_mut(), h.own_chain()) {
            k.ple_history.clone_from(&c.ple_history);
            (k.pos, k.resets) = (c.pos, sl.resets);
        }
        Ok(())
    }

    /// KV-1: makes `n` spare states and captures their graphs, so that a new conversation's first launches do not. Returns the
    /// device bytes taken beside the pool.
    pub fn warm_states(&mut self, n: usize) -> Result<usize> {
        let free0 = self.device_free()?;
        let mut made = Vec::new();
        for _ in 0..n {
            let Some(sl) = self.fresh_state()? else { break };
            made.push(self.swap_state(sl)?);
            self.warm_graphs()?;
        }
        // The first one out is the session's own state: back in place, the others spare.
        while let Some(sl) = made.pop() {
            let s = self.swap_state(sl)?;
            self.release_state(s)?;
        }
        Ok(free0.saturating_sub(self.device_free()?))
    }

    /// Forget the request: zero every state, reset the PLE token history and the position.
    pub fn reset(&mut self) -> Result<()> {
        self.new_run();
        self.forget_kept();
        if let Some(d) = self.draft.as_mut() {
            d.drop_bank();
        }
        // KV-1: the K / V blocks go back to the pool; those mapped later read as zeros.
        self.trim_rows(0)?;
        let pooled = self.mem.is_some();
        for mix in self.gdn.iter_mut().chain(self.qsa.iter_mut()) {
            match mix {
                MixState::Gdn { conv, ssm } => {
                    conv.zero_async(&self.stream)?;
                    ssm.zero_async(&self.stream)?;
                }
                MixState::Qsa { kv, raw, bkeys } => {
                    if pooled {
                        kv.zero_scales_async(&self.stream)?;
                    } else {
                        kv.zero_async(&self.stream)?;
                    }
                    raw.zero_async(&self.stream)?;
                    bkeys.zero_async(&self.stream)?;
                }
            }
        }
        for c in &mut self.ple_conv {
            c.zero_async(&self.stream)?;
        }
        if let Some(MtpDraft { state: MixState::Qsa { kv, raw, bkeys }, has_carry, .. }) = self.mtp.as_mut() {
            kv.zero_async(&self.stream)?;
            raw.zero_async(&self.stream)?;
            bkeys.zero_async(&self.stream)?;
            *has_carry = false;
        }
        self.stream.synchronize()?;
        self.ple_history.fill(i64::from(self.w.spec.eos[0]));
        self.pos = 0;
        self.txn.reset();
        self.pending.clear();
        self.poisoned = false;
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

    /// Q4-14c: whether launches of more than 8 tokens (prefill) sort the routed slots by expert ([`Gemv::set_moe_sort`];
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
        if self.dfeed_skip || self.dfeed_first >= rows {
            return Ok(());
        }
        if let (Some(d), Some(tp)) = (self.draft.as_mut(), self.taps.as_ref()) {
            let f = self.dfeed_first;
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

    /// Keeps the open step's anchor and its first `accepted` drafts: restores the snapshot and replays
    /// them unless all were accepted. The boundary moves to `start + accepted + 1`.
    pub fn commit(&mut self, accepted: usize) -> Result<Commit> {
        self.usable()?;
        let c = self.txn.commit(accepted as u64).map_err(txn_err)?;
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
            ops.qw.gdn(stream, shape, &mut s.qkvc, &b, &a, 2 * vh, neg_a, dt_bias, &mut s.beta, &mut s.g, ssm, &mut s.core, nt, Some(&mut s.gdn_scratch))?;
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

    /// Q4-13: loads the DFlash2 draft in `dir` (on the trunk plan, before the first token). From then
    /// on every launch copies the draft's taps and every committed token enters the draft's context.
    /// Returns the bytes the draft holds on the device (weights, context ring and buffers, taps).
    pub fn attach_draft(&mut self, dir: &Path) -> Result<u64> {
        self.attach_draft_with(dir, true)
    }

    /// [`Session::attach_draft`]; `own_ring` false (KV-1): the draft's context ring comes with [`Session::enable_pool`], which must
    /// follow before the first token.
    pub fn attach_draft_with(&mut self, dir: &Path, own_ring: bool) -> Result<u64> {
        // Q4-20: graphs captured before hold no taps for the draft.
        self.clear_graphs();
        if self.lw.is_some() || self.draft.is_some() {
            return Err(bad("a draft needs the trunk plan and attaches once".into()));
        }
        if self.pos != 0 || self.txn.committed() != 0 {
            return Err(bad("attach the draft before the first token".into()));
        }
        let h = self.w.spec.hidden as usize;
        // Q4-17f: with the weight arena (ASTRAL_Q4_ARENA=1) the draft's weights, ring, buffers and tap buffer are carved
        // from one more VMM range, as the trunk's weights are; the draft launches the trunk's kernel modules.
        let scope = if self.w.arena.is_some() { Some(self.ctx.bump_scope(self.ctx.mem_info()?.1)?) } else { None };
        let mut d = GpuDraft::open(&self.ctx, &self.reg, dir, h, self.w.lm_head.n, self.s.tmax, own_ring, &|t| self.embed_row(t))?;
        // L1 (v3.0.422, default off): ASTRAL_Q4_DRAFT_VOCAB=<file of token ids> proposes from those LM head rows only.
        // L1 (v3.0.428, default same): ASTRAL_Q4_HEAD_DRAFT=q8 with the NVFP4 head (ASTRAL_Q4_HEAD=nvfp4) gives the draft its
        // vocabulary rows in Q8_0, quantised from the checkpoint's BF16 rows as the Q8_0 head's rows are (only the drafts change).
        let head_draft_q8 = match std::env::var("ASTRAL_Q4_HEAD_DRAFT").as_deref() {
            Err(_) | Ok("" | "same") => false,
            Ok("q8") => true,
            Ok(v) => return Err(bad(format!("ASTRAL_Q4_HEAD_DRAFT={v} (same or q8)"))),
        };
        if head_draft_q8 && std::env::var_os("ASTRAL_Q4_DRAFT_VOCAB").is_none() {
            return Err(bad("ASTRAL_Q4_HEAD_DRAFT=q8 needs ASTRAL_Q4_DRAFT_VOCAB".into()));
        }
        if let Some(ids) = draft_vocab_ids()? {
            if head_draft_q8 && self.w.lm_head.tc_head {
                let mut ids = ids;
                ids.sort_unstable();
                ids.dedup();
                let m = self.w.head_rows_q8(&self.ctx, &ids)?;
                d.set_vocab_rows(&self.ctx, m, &ids)?;
            } else {
                d.set_vocab(&self.ctx, &self.w.lm_head, &ids)?;
            }
            eprintln!("qwen4 draft: proposing from {} of {} LM head rows", d.vocab_rows().unwrap_or(0), self.w.lm_head.n);
        }
        if self.s.lmax < d.spec.block {
            return Err(bad(format!("lmax {} below the draft block {}", self.s.lmax, d.spec.block)));
        }
        // The trunk plan with the draft's taps: the same visits and state slots as the session's, only
        // the tap annotations are new (each an attention input, one per feature slot).
        let dt = d.spec.taps(TapStyle::NextAttnInput);
        let plan = ExecutionPlan::trunk(&self.w.spec, Some(&dt)).map_err(bad)?;
        let bare = |v: &Visit| Visit { tap: None, ..*v };
        let mut slots: Vec<u32> = plan.visits.iter().filter_map(|v| v.tap).map(|t| t.slot).collect();
        slots.sort_unstable();
        if plan.visits.len() != self.plan.visits.len()
            || plan.visits.iter().zip(&self.plan.visits).any(|(a, b)| bare(a) != bare(b))
            || plan.visits.iter().filter_map(|v| v.tap).any(|t| t.point != TapPoint::AttnInput)
            || slots != (0..dt.config_layer_ids.len() as u32).collect::<Vec<u32>>()
        {
            return Err(bad("the draft's plan differs from the session's beyond one attention-input tap per feature".into()));
        }
        let stride = slots.len() * h;
        let cat = DeviceBuffer::zeroed(&self.ctx, self.s.tmax * stride)?;
        d.arena = scope.map(astral_gpu::BumpScope::finish).transpose()?;
        let bytes = d.weight_bytes + d.state_bytes + cat.bytes() as u64;
        self.plan = plan;
        self.taps = Some(Taps { cat, stride });
        self.draft = Some(d);
        Ok(bytes)
    }

    /// The attached draft (Q4-13).
    pub fn draft(&self) -> Option<&GpuDraft> {
        self.draft.as_ref()
    }

    /// The target's raw embedding row of `token` (BF16, widened).
    pub fn embed_row(&self, token: u32) -> Result<Vec<f32>> {
        let s = &self.w.spec;
        if token >= s.vocab {
            return Err(bad(format!("token {token} outside the vocabulary")));
        }
        let h = s.hidden as usize;
        let f = |b: &[u8]| b.as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)).collect();
        if let Some(r) = self.row_maps.as_ref().and_then(|m| m.row(m.emb, token as usize * 2 * h, 2 * h)) {
            return Ok(f(r));
        }
        let mut b = vec![0u8; 2 * h];
        self.w.set.read_range(&format!("{PREFIX}embed_tokens.weight"), u64::from(token) * 2 * h as u64, &mut b)?;
        Ok(f(&b))
    }

    /// Q4-13M: attaches the native MTP draft (on the trunk plan, without a DFlash2 draft, before the first token):
    /// loads `mtp.*` (the routed experts quantised to NVFP4), allocates its QSA state for the session's capacity and
    /// its buffers. `norm` picks the hidden norm, `depth` the most drafts a round may ask for (`lmax` must take
    /// anchor + drafts). Returns the device bytes (weights, state, buffers).
    pub fn attach_mtp(&mut self, norm: HNorm, depth: usize) -> Result<u64> {
        // Q4-20: graphs captured before hold no taps for the draft.
        self.clear_graphs();
        if self.lw.is_some() || self.draft.is_some() || self.mtp.is_some() {
            return Err(bad("the MTP draft needs the trunk plan, no other draft, and attaches once".into()));
        }
        if self.pos != 0 || self.txn.committed() != 0 {
            return Err(bad("attach the MTP draft before the first token".into()));
        }
        if depth == 0 || self.s.lmax < depth + 1 {
            return Err(bad(format!("MTP depth {depth}: needs 1..={} (lmax - 1)", self.s.lmax.saturating_sub(1))));
        }
        let sp = self.w.spec.clone();
        let mut l = Load {
            set: &self.w.set,
            ctx: &self.ctx,
            bytes: 0,
            dense_q8: false,
            dense_b128: false,
            dense_keep: Vec::new(),
            dense_low: Vec::new(),
            dense_low_max: 31,
            dense_q6: false,
            q6_max: 0,
            experts_gguf: None,
            hc_q8: false,
            overlay: None,
            overlaid: Default::default(),
        };
        let w = MtpWeights::load(&mut l, &sp)?;
        let q = &sp.qsa;
        let (h, st) = (sp.hidden as usize, sp.hc.streams as usize);
        let (sh, t, c) = (h * st, self.s.tmax, q.compress);
        let ring = indexer_ring_rows(u64::from(self.capacity), t as u64, u64::from(c)) as usize;
        let nbmax = (self.capacity / c) as usize;
        let (kvh, hd, idim) = (q.kv_heads as usize, q.head_dim as usize, q.index_head_dim as usize);
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(&self.ctx, n.max(1));
        let state = MixState::Qsa { kv: QsaKv::new(&self.ctx, self.capacity as usize, kvh, hd, false)?, raw: z(ring * idim)?, bkeys: z(nbmax * idim)? };
        let m = MtpDraft {
            w,
            norm,
            depth,
            state,
            th: z(t * sh)?,
            hin: z(t * sh)?,
            carry: z(sh)?,
            has_carry: false,
            selfh: z(sh)?,
            ep: z(t * h)?,
            ones: DeviceBuffer::from_slice(&self.ctx, &vec![1.0f32; t * st])?,
            zids: DeviceBuffer::zeroed(&self.ctx, t * st)?,
            emb1: DeviceBuffer::zeroed(&self.ctx, h)?,
        };
        let bytes = m.w.bytes as u64 + m.state_bytes();
        self.mtp = Some(m);
        Ok(bytes)
    }

    /// Q4-13M: the attached MTP draft's (most drafts per round, hidden norm, weight bytes, state bytes).
    pub fn mtp_info(&self) -> Option<(usize, HNorm, u64, u64)> {
        self.mtp.as_ref().map(|m| (m.depth, m.norm, m.w.bytes as u64, m.state_bytes()))
    }

    /// Q4-13M: switches the MTP draft's hidden norm; only before the first token (after [`Session::reset`]), so that
    /// every row of its state used the same norm.
    pub fn set_mtp_norm(&mut self, norm: HNorm) -> Result<()> {
        if self.pos != 0 || self.txn.committed() != 0 {
            return Err(bad("the MTP hidden norm changes only before the first token".into()));
        }
        self.mtp.as_mut().ok_or_else(|| bad("no MTP draft attached".into()))?.norm = norm;
        Ok(())
    }

    /// Q4-13M: the committed tokens `tokens` (at `pos..`, their final streams in the last launch's first rows) enter
    /// the MTP block as (streams of the position before, embedding): the carry with `tokens[0]`, then each row with
    /// the next token; the last row becomes the carry. The first launch of a request has no carry and drops
    /// `tokens[0]`.
    fn feed_mtp(&mut self, pos: u32, tokens: &[u32]) -> Result<()> {
        let Some(m) = self.mtp.as_mut() else { return Ok(()) };
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        let sh = (self.w.spec.hidden * self.w.spec.hc.streams) as usize;
        let st = &self.stream;
        let (rows, toks, p0) = if m.has_carry {
            m.hin.copy_range_from_async(0, &m.carry, 0, sh, st)?;
            m.hin.copy_range_from_async(sh, &m.th, 0, (n - 1) * sh, st)?;
            (n, tokens, pos.checked_sub(1).ok_or_else(|| bad("MTP carry at position 0".into()))?)
        } else if pos == 0 {
            m.hin.copy_range_from_async(0, &m.th, 0, (n - 1) * sh, st)?;
            (n - 1, &tokens[1..], 0)
        } else {
            return Err(bad(format!("MTP feed at {pos} without a carry")));
        };
        m.carry.copy_range_from_async(0, &m.th, (n - 1) * sh, sh, st)?;
        m.has_carry = true;
        if rows > 0 {
            self.mtp_run(toks, p0, false)?;
        }
        Ok(())
    }

    /// Q4-13M: one MTP launch of `tokens.len()` rows at `pos..`: the input streams in `hin`'s first rows, the
    /// tokens' embeddings. Keeps the last row's output streams in `selfh`; with `head`, the last row's draft
    /// logits go to `s.logits` (row 0).
    fn mtp_run(&mut self, tokens: &[u32], pos: u32, head: bool) -> Result<()> {
        let Session { w, stream, ops, s, capacity, mtp, .. } = self;
        let m = mtp.as_mut().ok_or_else(|| bad("no MTP draft attached".into()))?;
        let sp = &w.spec;
        let (h, stn) = (sp.hidden, sp.hc.streams);
        let (hu, shw) = (h as usize, (h * stn) as usize);
        let t = tokens.len();
        if t == 0 || t > s.tmax || pos as usize + t > *capacity as usize {
            return Err(bad(format!("MTP launch of {t} rows at {pos} (tmax {}, capacity {capacity})", s.tmax)));
        }
        let nt = t as u32;
        let eps = sp.rms_eps as f32;
        // Embedding rows.
        let emb_name = format!("{PREFIX}embed_tokens.weight");
        let mut b = vec![0u8; 2 * hu];
        let mut rows = vec![0u16; t * hu];
        for (i, &tok) in tokens.iter().enumerate() {
            if tok >= sp.vocab {
                return Err(bad(format!("token {tok} outside the vocabulary")));
            }
            w.set.read_range(&emb_name, u64::from(tok) * 2 * hu as u64, &mut b)?;
            for (d, c) in rows[i * hu..(i + 1) * hu].iter_mut().zip(b.as_chunks::<2>().0) {
                *d = u16::from_le_bytes(*c);
            }
        }
        if t == 1 {
            m.emb1.copy_from_slice(&rows)?;
            ops.q4.embed_streams(stream, &m.emb1, &mut s.inp, h, 1, 1)?;
        } else {
            s.emb.copy_prefix_from_slice(&rows)?;
            ops.q4.embed_streams(stream, &s.emb, &mut s.inp, h, 1, nt)?;
        }
        s.pos.copy_prefix_from_slice(&row_positions(pos, t))?;
        // e: fc_embedding . enorm(embedding), per row.
        ops.q4.rms_groups(stream, &s.inp, hu, &m.w.enorm, &mut s.o, hu, h, 1, eps, nt)?;
        mm(ops, stream, &m.w.fc_e, &s.o, &mut m.ep, t, &s.zero_ids)?;
        // h: hnorm over all streams (or each), fc_hidden per stream, plus e in every stream.
        let (group, groups) = match m.norm {
            HNorm::Global => (h * stn, 1),
            HNorm::PerStream => (h, stn),
        };
        ops.q4.rms_groups(stream, &m.hin, shw, &m.w.hnorm, &mut s.n, shw, group, groups, eps, nt)?;
        mm(ops, stream, &m.w.fc_h, &s.n, &mut s.x, t * stn as usize, &m.zids)?;
        ops.q4.hc_inject(stream, &mut s.x, &m.ep, &m.ones, stn, h, nt)?;
        s.n_ready = false;
        s.route_visit = ROUTE_LOG_VISITS;
        layer_forward(ops, stream, sp, &m.w.layer, &mut m.state, None, s, *capacity, nt, TapDst::None, None, None, None, None)?;
        m.selfh.copy_range_from_async(0, &s.x, (t - 1) * shw, shw, stream)?;
        if head {
            let hc = &m.w.head;
            ops.q4.rms_groups(stream, &s.x, shw, &hc.norm, &mut s.n, shw, h, stn, eps, nt)?;
            mm(ops, stream, &hc.dz, &s.n, &mut s.dz, t, &s.zero_ids)?;
            ops.q4.hc_mix(stream, &s.n, &s.dz, hc.dz.n as usize, &hc.up, sp.hc.lowrank, &mut s.inp, None, stn, h, nt)?;
            let last = s.inp.view((t - 1) * hu, hu)?;
            mm(ops, stream, &w.lm_head, &last, &mut s.logits, 1, &s.zero_ids)?;
        }
        stream.synchronize()
    }

    /// Q4-13M: the MTP draft's `depth` tokens after `anchor` (sampled from the last logits, not yet consumed) at the
    /// committed boundary, outside any speculative step: the first step on the trunk's streams of the last committed
    /// position, each later one on the block's own output. With `logits`, each step's draft logits are appended.
    pub fn propose_mtp(&mut self, anchor: u32, depth: usize, mut logits: Option<&mut Vec<f32>>) -> Result<Vec<u32>> {
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("propose inside a speculative step".into()));
        }
        let (most, has_carry) = self.mtp.as_ref().map(|m| (m.depth, m.has_carry)).ok_or_else(|| bad("no MTP draft attached".into()))?;
        if depth == 0 || depth > most {
            return Err(bad(format!("MTP depth {depth}: attached for 1..={most}")));
        }
        if !has_carry || self.pos == 0 {
            return Err(bad("MTP propose before the first committed token".into()));
        }
        let sh = (self.w.spec.hidden * self.w.spec.hc.streams) as usize;
        let v = self.w.spec.vocab as usize;
        let mut drafts = Vec::with_capacity(depth);
        let mut tok = anchor;
        for i in 0..depth {
            {
                let MtpDraft { hin, carry, selfh, .. } = self.mtp.as_mut().expect("checked above");
                hin.copy_range_from_async(0, if i == 0 { carry } else { selfh }, 0, sh, &self.stream)?;
            }
            self.mtp_run(&[tok], self.pos - 1 + i as u32, true)?;
            tok = match logits.as_deref_mut() {
                // The checks keep the logits; the host picks from them.
                Some(out) => {
                    let l = self.s.logits.to_vec_range(0, v)?;
                    out.extend_from_slice(&l);
                    first_max(&l)
                }
                None => self.greedy_rows(1)?[0],
            };
            drafts.push(tok);
        }
        Ok(drafts)
    }

    /// Q4-13M check: the final trunk streams of the last launch's first `rows` rows (host copy).
    pub fn mtp_trunk_rows(&self, rows: usize) -> Result<Vec<f32>> {
        let m = self.mtp.as_ref().ok_or_else(|| bad("no MTP draft attached".into()))?;
        m.th.to_vec_range(0, rows * (self.w.spec.hidden * self.w.spec.hc.streams) as usize)
    }

    /// Q4-13: the draft's `block - 1` tokens after `anchor` (sampled from the last logits, not yet
    /// consumed) at the committed boundary, outside any speculative step. With `detail`, the draft
    /// rows' candidates and selector gates.
    pub fn propose(&mut self, anchor: u32, detail: Option<&mut ProposalDetail>) -> Result<Vec<u32>> {
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("propose inside a speculative step".into()));
        }
        if self.dlazy && detail.is_none() {
            return Ok(self.propose_drawn(anchor, Draw::default())?.ids);
        }
        self.feed(true, &mut [])?;
        let row = self.embed_row(anchor)?;
        let d = self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?;
        d.propose(&self.ops.gemv, &self.stream, &self.w.lm_head, &row, anchor, self.pos, detail)
    }

    /// L1 (v3.0.428, `ASTRAL_Q4_DRAFT_TAIL`, experimental): [`GpuDraft::propose_tail`] at the committed boundary.
    pub fn propose_tail(&mut self, anchor: u32) -> Result<Option<Vec<u32>>> {
        self.usable()?;
        if self.txn.open_step().is_some() {
            return Err(bad("propose inside a speculative step".into()));
        }
        let d = self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?;
        d.propose_tail(&self.stream, anchor, self.pos)
    }

    /// Drops the open step: the state returns to the snapshot, the boundary stays.
    pub fn rollback(&mut self) -> Result<()> {
        self.usable()?;
        let s = self.txn.rollback().map_err(txn_err)?;
        self.pending.clear();
        if self.lazy.as_ref().is_some_and(|z| z.open) {
            return self.keep_rows(s.start, &[]);
        }
        self.restore(s.start)
    }

    /// KV-3: whether a verify started now is a lazy one ([`Lazy`]).
    fn lazy_on(&self) -> bool {
        self.lazy.is_some() && self.commit_mode == CommitMode::StateOnly && self.fault == TxnFault::None && self.mtp.is_none() && self.lw.is_none()
    }

    /// KV-3: the address the state's buffers are offsets from.
    fn state_base(&self) -> u64 {
        self.mem.as_ref().map_or(0, |m| m.range.base())
    }

    /// KV-3: [`Session::verify_launch`] without a snapshot: the kept rows of the step before update the state first, the step's own do not.
    fn verify_lazy_with(&mut self, tokens: &[u32], greedy: bool) -> Result<usize> {
        let t = tokens.len();
        if self.pos as usize + t > self.capacity as usize {
            return Err(bad(format!("verify of {t} tokens at {} (capacity {})", self.pos, self.capacity)));
        }
        if !self.reserve_rows(self.pos as usize + t)? {
            return Err(bad(format!("verify of {t} tokens at {}: the block pool has no room", self.pos)));
        }
        let step = self.txn.begin(t as u64 - 1).map_err(txn_err)?;
        // Cleared only when the launch completes: a failure past this point leaves the state undefined.
        self.poisoned = true;
        if step.start != u64::from(self.pos) {
            return Err(bad(format!("boundary {} but position {}", step.start, self.pos)));
        }
        self.pending.clear();
        self.pending.extend_from_slice(tokens);
        let history = self.ple_history.clone();
        self.feed(true, &mut [])?;
        self.taps_nth += 1;
        self.upload(tokens)?;
        let seg = self.seg(None, t as u32)?;
        let tab = rows_table(&[seg])?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.tab_pin.as_mut_slice()[..tab.len()].copy_from_slice(&tab);
        z.tab.copy_prefix_from_pinned_async(&z.tab_pin, tab.len(), &self.stream)?;
        let write = 1 - z.last;
        self.run_lazy((t, write, 1))?;
        self.cands_ahead(t)?;
        if greedy && self.gpu_greedy {
            self.enqueue_greedy_rows(t)?;
        }
        self.stream.synchronize()?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        (z.last, z.nth, z.open, z.history) = (write, z.nth + 1, true, history);
        self.unmade = Unmade::default();
        self.pos += t as u32;
        self.poisoned = false;
        Ok(t)
    }

    /// KV-3: ends the open lazy step at `start` plus the kept tokens `toks`: the state's updates are left to the next verify, the PLE
    /// token history is brought up to date.
    fn keep_rows(&mut self, start: u64, toks: &[u32]) -> Result<()> {
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.open = false;
        self.unmade = Unmade { nth: z.nth, k0: 0, k: toks.len() as u32 };
        self.ple_history = std::mem::take(&mut z.history);
        if let Some(p) = self.w.layers.iter().find_map(|l| l.ple.as_ref()).filter(|_| !toks.is_empty()) {
            let t: Vec<i64> = toks.iter().map(|&x| i64::from(x)).collect();
            p.hash.ids(&mut self.ple_history, &t);
        }
        self.pos = u32::try_from(start).map_err(|_| bad(format!("boundary {start}")))? + toks.len() as u32;
        Ok(())
    }

    /// Drops every captured graph (of this state; KV-3: and those shared by all states).
    fn clear_graphs(&mut self) {
        self.graph.execs.clear();
        if let Some(z) = self.lazy.as_mut() {
            z.execs.clear();
        }
    }

    fn forget_kept(&mut self) {
        (self.unmade, self.unfed) = (Unmade::default(), Unmade::default());
        if let Some(z) = self.lazy.as_mut() {
            z.open = false;
        }
    }

    /// KV-3: the table entry of a state (None: the session's own) with `n` new rows and the updates it lacks. Refused when their record is
    /// gone.
    fn seg(&self, slot: Option<&StateSlot>, n: u32) -> Result<Seg> {
        let (base, pos, u) = slot.map_or_else(|| (self.state_base(), self.pos, self.unmade), |s| (s.mem.range.base(), s.pos, s.unmade));
        let nth = self.lazy.as_ref().map_or(0, |z| z.nth);
        if u.k > 0 && u.nth != nth {
            return Err(bad(format!("the updates of {} rows at {pos} are in record {}, the last is {nth}: the state is lost", u.k, u.nth)));
        }
        Ok(Seg { base, pos, n, k0: u.k0, k: u.k })
    }

    /// KV-3: makes the state updates the last commit left to the next verify. A no-op without any.
    fn settle(&mut self) -> Result<()> {
        self.feed(true, &mut [])?;
        if self.unmade.k == 0 {
            return Ok(());
        }
        let seg = self.seg(None, 0)?;
        let was = std::mem::replace(&mut self.poisoned, true);
        self.settle_segs(&[seg], 1)?;
        self.unmade = Unmade::default();
        self.poisoned = was;
        Ok(())
    }

    fn settle_segs(&mut self, segs: &[Seg], n: u32) -> Result<()> {
        let tab = rows_table(segs)?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.tab_pin.as_mut_slice()[..tab.len()].copy_from_slice(&tab);
        z.tab.copy_prefix_from_pinned_async(&z.tab_pin, tab.len(), &self.stream)?;
        let last = z.last;
        self.run_lazy((0, last, n))?;
        self.stream.synchronize()
    }

    /// KV-3: [`Session::settle`] for states the session does not run on (before a verify that is not theirs, or before one is copied or
    /// given up to another use). Nothing is launched when none lacks updates.
    pub fn settle_slots(&mut self, slots: &mut [&mut StateSlot]) -> Result<()> {
        self.feed(false, slots)?;
        for some in slots.chunks_mut(SEGS_MAX) {
            let segs = some.iter().filter(|s| s.unmade.k > 0).map(|s| self.seg(Some(&**s), 0)).collect::<Result<Vec<_>>>()?;
            if !segs.is_empty() {
                self.settle_segs(&segs, SEGS_MAX as u32)?;
                some.iter_mut().for_each(|s| s.unmade = Unmade::default());
            }
        }
        Ok(())
    }

    /// KV-3: the context rows the draft's rings lack, of the session's own state (None) and of `slots`: row i of the taps to its place.
    fn feed_table(&self, slots: &[Option<&StateSlot>]) -> Result<Vec<DraftRow>> {
        let mut t = vec![DraftRow::default(); ROWS_MAX];
        for s in slots {
            let (base, pos, u) = s.map_or_else(|| (self.state_base(), self.pos, self.unfed), |s| (s.mem.range.base(), s.pos, s.unfed));
            if u.k == 0 {
                continue;
            }
            if u.nth != self.taps_nth || u.k > pos || (u.k0 + u.k) as usize > ROWS_MAX {
                return Err(bad(format!("{} context rows before {pos} are of launch {}, the last is {}: the draft's context is lost", u.k, u.nth, self.taps_nth)));
            }
            for j in 0..u.k {
                t[(u.k0 + j) as usize] = DraftRow { base, pos: pos - u.k + j, first: 0 };
            }
        }
        Ok(t)
    }

    /// KV-3: writes the context rows that those of `slots` lack, and with `own` the session's own ring. Nothing is launched when none does.
    fn feed(&mut self, own: bool, slots: &mut [&mut StateSlot]) -> Result<()> {
        if !(own && self.unfed.k > 0) && slots.iter().all(|s| s.unfed.k == 0) {
            return Ok(());
        }
        let of: Vec<Option<&StateSlot>> = own.then_some(None).into_iter().chain(slots.iter().map(|s| Some(&**s))).collect();
        let t = self.feed_table(&of)?;
        let (d, tp) = (self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?, self.taps.as_ref().ok_or_else(|| bad("no taps".into()))?);
        d.feed_rows(&self.ops.gemv, &self.stream, &tp.cat, &t)?;
        if own {
            self.unfed = Unmade::default();
        }
        slots.iter_mut().for_each(|s| s.unfed = Unmade::default());
        Ok(())
    }

    /// KV-3: whether one proposal serves several conversations ([`Session::propose_shares`]).
    pub fn proposes_shares(&self) -> bool {
        self.dlazy
    }

    /// ASTRAL_Q4_DRAFT_TEMP: [`Session::propose`] with the drafts drawn as `draw` says (needs [`Session::proposes_shares`]).
    pub fn propose_drawn(&mut self, anchor: u32, draw: Draw) -> Result<Guess> {
        let r = self.propose_shares(&mut [Share { slot: None, tokens: &[anchor] }], &[ROWS_MAX], &[draw])?;
        Ok(r.into_iter().next().unwrap_or_default())
    }

    /// KV-3: the drafts after the anchor (its one token) of every share whose `rows` are at least 2, that many less one, drawn as its
    /// `draws` says; one launch for all of them. Every state whose ring lacks context rows must be among the shares.
    pub fn propose_shares(&mut self, shares: &mut [Share<'_>], rows: &[usize], draws: &[Draw]) -> Result<Vec<Guess>> {
        self.usable()?;
        let mut out = vec![Guess::default(); shares.len()];
        let (mut asks, mut whose) = (Vec::new(), Vec::new());
        for (i, (s, &n)) in shares.iter().zip(rows).enumerate().filter(|&(_, (_, &n))| n > 1) {
            let (base, pos, open) = s.slot.as_ref().map_or_else(|| (self.state_base(), self.pos, self.txn.open_step()), |l| (l.mem.range.base(), l.pos, l.txn.open_step()));
            let (&[anchor, ..], None) = (s.tokens, open) else { return Err(bad("a proposal without an anchor or inside a speculative step".into())) };
            asks.push(Ask { base, pos, anchor, row: self.embed_row(anchor)?, n, draw: draws.get(i).copied().unwrap_or_default() });
            whose.push(i);
        }
        if asks.is_empty() {
            return Ok(out);
        }
        let feed = self.feed_table(&shares.iter().map(|s| s.slot.as_deref()).collect::<Vec<_>>())?;
        let (d, tp) = (self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?, self.taps.as_ref().ok_or_else(|| bad("no taps".into()))?);
        let r = d.propose_rows(&self.ops.gemv, &self.stream, &self.w.lm_head, &tp.cat, &asks, &feed)?;
        for s in shares.iter_mut() {
            *s.slot.as_deref_mut().map_or(&mut self.unfed, |l| &mut l.unfed) = Unmade::default();
        }
        for (i, r) in whose.into_iter().zip(r) {
            out[i] = r;
        }
        Ok(out)
    }

    /// KV-3: [`StateSlot::lacks`] of the session's own state.
    pub fn lacks(&self) -> bool {
        self.unmade.k > 0 || self.unfed.k > 0
    }

    /// KV-3: whether several conversations' rows can go into one verify ([`Session::verify_shares`]).
    pub fn merges(&self) -> bool {
        self.lazy_on() && self.kvp.is_some()
    }

    /// KV-3: [`Session::propose`] on the state in `slot` (None: the session's own), and the draft's chance that each token and those before
    /// it are all right.
    pub fn propose_for(&mut self, slot: Option<&mut StateSlot>, anchor: u32) -> Result<(Vec<u32>, Vec<f32>)> {
        let Some(sl) = slot else {
            let d = self.propose(anchor, None)?;
            let c = self.draft.as_ref().map_or(Ok(Vec::new()), |g| g.chances(d.len()))?;
            return Ok((d, c));
        };
        if self.dlazy || sl.txn.open_step().is_some() {
            return Err(bad("propose for another state inside a speculative step, or beside propose_shares".into()));
        }
        let row = self.embed_row(anchor)?;
        let d = self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?;
        d.exchange(&mut sl.ring, &mut sl.draft_graph);
        let r = d.propose(&self.ops.gemv, &self.stream, &self.w.lm_head, &row, anchor, sl.pos, None).and_then(|t| d.chances(t.len()).map(|c| (t, c)));
        d.exchange(&mut sl.ring, &mut sl.draft_graph);
        r
    }

    /// KV-3: one verify of the rows of several conversations (at most lmax in all), each at its own boundary: opens a step in every one
    /// that has tokens and returns the number of rows; the logits rows follow the shares' order. A row's result can differ in the last
    /// digits from the one it has alone: some kernels are chosen by the number of rows. Every state that lacks updates of the last verify
    /// must be among the shares or settled before. After a failure the states of all shares are undefined ([`Session::reset`] each).
    pub fn verify_shares(&mut self, shares: &mut [Share<'_>]) -> Result<usize> {
        self.usable()?;
        let rows: usize = shares.iter().map(|s| s.tokens.len()).sum();
        if !self.merges() || rows == 0 || rows > self.s.lmax || shares.len() > SEGS_MAX || shares.iter().filter(|s| s.slot.is_none()).count() > 1 {
            return Err(bad(format!("a merged verify of {rows} rows of {} conversations", shares.len())));
        }
        for s in shares.iter_mut().filter(|s| !s.tokens.is_empty()) {
            let t = s.tokens.len();
            let (pos, txn) = s.slot.as_ref().map_or((self.pos, &self.txn), |l| (l.pos, &l.txn));
            let end = pos as usize + t;
            if end > self.capacity as usize || txn.open_step().is_some() || txn.committed() != u64::from(pos) {
                return Err(bad(format!("a merged verify of {t} tokens at {pos}, boundary {} (capacity {})", txn.committed(), self.capacity)));
            }
            let room = match s.slot.as_deref_mut() {
                Some(l) => self.reserve_slot_rows(l, end)?,
                None => self.reserve_rows(end)?,
            };
            if !room {
                return Err(bad(format!("a merged verify of {t} tokens at {pos}: the block pool has no room")));
            }
        }
        self.feed(shares.iter().any(|s| s.slot.is_none()), &mut shares.iter_mut().filter_map(|s| s.slot.as_deref_mut()).collect::<Vec<_>>())?;
        self.taps_nth += 1;
        let segs = shares.iter().map(|s| self.seg(s.slot.as_deref(), s.tokens.len() as u32)).collect::<Result<Vec<_>>>()?;
        // The inputs of all rows; each conversation's PLE history moves with its own tokens.
        let (mut emb, mut ple, mut parts, mut after) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut r0 = 0;
        for s in shares.iter() {
            let before = s.slot.as_ref().map_or(&self.ple_history, |l| &l.ple_history);
            let t = s.tokens.len();
            if t > 0 {
                let st = self.prepare(s.tokens, before)?;
                emb.extend_from_slice(&st.emb);
                ple.extend_from_slice(st.ple.as_deref().unwrap_or_default());
                after.push(st.hist_out);
            } else {
                after.push(before.clone());
            }
            parts.push((r0, t, before.clone()));
            r0 += t;
        }
        self.drop_cands();
        // From here a failure leaves the states undefined: their steps stay open, the session's own is poisoned.
        let own = shares.iter().any(|s| s.slot.is_none());
        self.poisoned = own;
        for (s, hist) in shares.iter_mut().zip(after) {
            let Share { slot, tokens } = s;
            let (txn, pos, history, unmade) = match slot.as_deref_mut() {
                Some(l) => (&mut l.txn, &mut l.pos, &mut l.ple_history, &mut l.unmade),
                None => (&mut self.txn, &mut self.pos, &mut self.ple_history, &mut self.unmade),
            };
            if !tokens.is_empty() {
                txn.begin(tokens.len() as u64 - 1).map_err(txn_err)?;
            }
            *pos += tokens.len() as u32;
            (*history, *unmade) = (hist, Unmade::default());
        }
        // Rows a prefill copied ahead are overwritten here.
        self.staged = self.staged.take().filter(|s| !s.preloaded);
        self.pin.emb.as_mut_slice()[..emb.len()].copy_from_slice(&emb);
        self.s.emb.copy_prefix_from_pinned_async(&self.pin.emb, emb.len(), &self.stream)?;
        if !ple.is_empty() {
            self.pin.ple.as_mut_slice()[..ple.len()].copy_from_slice(&ple);
            self.s.ple_rows.copy_prefix_from_pinned_async(&self.pin.ple, ple.len(), &self.stream)?;
        }
        let tab = rows_table(&segs)?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.tab_pin.as_mut_slice()[..tab.len()].copy_from_slice(&tab);
        z.tab.copy_prefix_from_pinned_async(&z.tab_pin, tab.len(), &self.stream)?;
        let write = 1 - z.last;
        self.run_lazy((rows, write, SEGS_MAX as u32))?;
        self.cands_ahead(rows)?;
        self.stream.synchronize()?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        (z.last, z.nth, z.parts) = (write, z.nth + 1, parts);
        self.poisoned = false;
        Ok(rows)
    }

    /// KV-3: [`Session::commit`] of the step share `i` of the last merged verify opened: its anchor and first `accepted` drafts stay.
    pub fn commit_share(&mut self, i: usize, share: &mut Share<'_>, accepted: usize) -> Result<Commit> {
        self.usable()?;
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        let nth = z.nth;
        let (r0, t, history) = z.parts.get_mut(i).map(|p| (p.0, p.1, std::mem::take(&mut p.2))).ok_or_else(|| bad(format!("no share {i} in the last merged verify")))?;
        let toks = share.tokens;
        if t != toks.len() || accepted >= t {
            return Err(bad(format!("commit of {accepted} drafts of share {i}: {} tokens, {t} verified", toks.len())));
        }
        let (txn, pos, hist, unmade, unfed) = match share.slot.as_deref_mut() {
            Some(l) => (&mut l.txn, &mut l.pos, &mut l.ple_history, &mut l.unmade, &mut l.unfed),
            None => (&mut self.txn, &mut self.pos, &mut self.ple_history, &mut self.unmade, &mut self.unfed),
        };
        let c = txn.commit(accepted as u64).map_err(txn_err)?;
        let n = accepted + 1;
        *hist = history;
        if let Some(p) = self.w.layers.iter().find_map(|l| l.ple.as_ref()) {
            let ids: Vec<i64> = toks[..n].iter().map(|&x| i64::from(x)).collect();
            p.hash.ids(hist, &ids);
        }
        *pos = u32::try_from(c.committed).map_err(|_| bad(format!("boundary {}", c.committed)))?;
        *unmade = Unmade { nth, k0: r0 as u32, k: n as u32 };
        if self.dlazy {
            *unfed = Unmade { nth: self.taps_nth, ..*unmade };
            return Ok(c);
        }
        let (d, tp) = (self.draft.as_mut().ok_or_else(|| bad("no draft attached".into()))?, self.taps.as_ref().ok_or_else(|| bad("no taps".into()))?);
        let at = c.committed_before as u32;
        match share.slot.as_deref_mut() {
            Some(l) => {
                d.exchange(&mut l.ring, &mut l.draft_graph);
                let r = d.ingest_rows(&self.ops.gemv, &self.stream, &tp.cat, r0, n, at);
                d.exchange(&mut l.ring, &mut l.draft_graph);
                r?;
            }
            None => d.ingest_rows(&self.ops.gemv, &self.stream, &tp.cat, r0, n, at)?,
        }
        Ok(c)
    }

    /// KV-3: the greedy choices of the last verify's first `rows` rows ([`Session::verify_shares`]).
    pub fn choices(&mut self, rows: usize) -> Result<Vec<u32>> {
        self.greedy_rows(rows)
    }

    /// KV-3: the kernels of `key` (see [`Lazy::execs`]) on the session's stream, from its graph when graphs are on.
    fn run_lazy(&mut self, key: (usize, usize, u32)) -> Result<()> {
        if self.graph.level > 1 && !self.lazy.as_ref().is_some_and(|z| z.execs.iter().any(|(k, _)| *k == key)) {
            self.capture_lazy(key)?;
        }
        let z = self.lazy.as_ref().ok_or_else(no_lazy)?;
        match z.execs.iter().find(|(k, _)| *k == key) {
            Some((_, g)) => {
                g.launch(&self.stream)?;
                self.graph.replays += 1;
                Ok(())
            }
            None => self.lazy_kernels(key),
        }
    }

    fn capture_lazy(&mut self, key: (usize, usize, u32)) -> Result<()> {
        self.stream.begin_capture()?;
        let body = self.lazy_kernels(key);
        let end = self.stream.end_capture();
        match (body.and(end), self.lazy.as_mut()) {
            (Ok(g), Some(z)) => z.execs.push((key, g)),
            (Err(e), _) => {
                eprintln!("qwen4: graph capture of a lazy verify of {} rows failed, launching eagerly from now on: {e}", key.0);
                self.graph.level = 0;
            }
            _ => {}
        }
        Ok(())
    }

    fn lazy_kernels(&mut self, (t, write, segs): (usize, usize, u32)) -> Result<()> {
        if t == 0 {
            return self.settle_kernels(write, segs);
        }
        let z = self.lazy.as_mut().ok_or_else(no_lazy)?;
        z.run = Some(segs);
        let last = std::mem::replace(&mut z.last, 1 - write);
        let r = self.launch_kernels(t, t, None, None, None);
        if let Some(z) = self.lazy.as_mut() {
            (z.run, z.last) = (None, last);
        }
        r
    }

    /// KV-3: the recurrent updates of the kept rows of record `last` alone, in plan order.
    fn settle_kernels(&mut self, last: usize, segs: u32) -> Result<()> {
        let base = self.state_base();
        let Session { w, stream, plan, gdn, ple_conv, s, lazy, .. } = self;
        let z = lazy.as_ref().ok_or_else(no_lazy)?;
        let (sp, rec) = (&w.spec, &z.rec[last]);
        let g = &sp.gdn;
        let qkvw = ((2 * g.key_heads + g.value_heads) * g.key_dim) as usize;
        let row = qkvw + (g.value_heads * g.value_dim) as usize;
        let (mut gi, mut pi) = (0, 0);
        for v in &plan.visits {
            if v.ple_inject {
                let hist = (sp.ple.conv_kernel - 1) * sp.ple.dilation;
                z.rows.ple_conv_state(stream, &rec.ple[pi], &z.tab, StateOff::of(&ple_conv[pi], base)?, sp.hidden * sp.hc.streams, hist, segs)?;
                pi += 1;
            }
            if let MixState::Gdn { conv, ssm } = &gdn[if v.kind == LayerKind::Gdn { v.state_slot as usize } else { continue }] {
                let r = &rec.gdn[gi];
                gi += 1;
                z.rows.conv_state(stream, &r.qkvz, row, &z.tab, StateOff::of(conv, base)?, qkvw as u32, segs)?;
                z.rows.gdn_recur(stream, &r.rows(), &r.rows(), qkvw, &z.tab, StateOff::of(ssm, base)?, &mut s.core, g.key_heads, g.value_heads, 0, segs, None)?;
            }
        }
        Ok(())
    }

    /// Copies the in-place state into the snapshot (allocated on first use), ordered on the stream
    /// before the step's kernels.
    fn snapshot(&mut self) -> Result<()> {
        if self.snap.is_none() {
            let z = |b: &DeviceBuffer<f32>| DeviceBuffer::<f32>::zeroed(&self.ctx, b.len());
            let mut gdn = Vec::with_capacity(self.gdn.len());
            for m in &self.gdn {
                let MixState::Gdn { conv, ssm } = m else {
                    return Err(bad("a QSA state among the GDN slots".into()));
                };
                gdn.push((z(conv)?, z(ssm)?));
            }
            let ple_conv = self.ple_conv.iter().map(z).collect::<Result<Vec<_>>>()?;
            let batch_on = std::env::var_os("ASTRAL_Q4_SNAP_BATCH").is_some_and(|v| v == "1");
            self.snap = Some(Snapshot { gdn, ple_conv, ple_history: Vec::new(), batch_on, batch: None });
        }
        let Session { gdn, ple_conv, ple_history, stream, snap, ops, ctx, .. } = self;
        let snap = snap.as_mut().expect("allocated above");
        if snap.batch_on {
            if let Some(key) = snap_pairs(gdn, ple_conv, snap) {
                if snap.batch.as_ref().is_none_or(|b| b.key != key) {
                    let (sv, rs) = (snap_chunks(&key, true), snap_chunks(&key, false));
                    let n = u32::try_from(sv.len() / 3).map_err(|_| bad("snapshot chunks".into()))?;
                    snap.batch = Some(SnapBatch { key, save: DeviceBuffer::from_slice(ctx, &sv)?, restore: DeviceBuffer::from_slice(ctx, &rs)?, n });
                }
                let b = snap.batch.as_ref().expect("built above");
                ops.q4.copy_chunks(stream, &b.save, b.n)?;
                snap.ple_history.clone_from(ple_history);
                return Ok(());
            }
            snap.batch = None;
        }
        for (m, (c2, s2)) in gdn.iter().zip(&mut snap.gdn) {
            let MixState::Gdn { conv, ssm } = m else {
                return Err(bad("a QSA state among the GDN slots".into()));
            };
            c2.copy_from_device_async(conv, stream)?;
            s2.copy_from_device_async(ssm, stream)?;
        }
        for (c2, c) in snap.ple_conv.iter_mut().zip(ple_conv.iter()) {
            c2.copy_from_device_async(c, stream)?;
        }
        snap.ple_history.clone_from(ple_history);
        Ok(())
    }

    /// Back to the snapshot at boundary `start` (the session is poisoned if a copy fails).
    fn restore(&mut self, start: u64) -> Result<()> {
        let Session { gdn, ple_conv, ple_history, stream, snap, fault, poisoned, pos, plan, ops, .. } = self;
        let snap = snap.as_ref().ok_or_else(|| bad("restore without a snapshot".into()))?;
        // LQ-R02's fault arm: the GDN slots of extra-pass visits, left as the step wrote them.
        let mut extra = vec![false; gdn.len()];
        if *fault == TxnFault::SkipExtraPassRestore {
            for (i, v) in plan.visits.iter().enumerate() {
                if v.kind == LayerKind::Gdn && plan.pass_of(i) > 0 {
                    extra[v.state_slot as usize] = true;
                }
            }
        }
        *poisoned = true;
        // L4 (ASTRAL_Q4_SNAP_BATCH=1): the chunk list the snapshot used, if the buffers are still those (no fault arm).
        let batch = snap.batch.as_ref().filter(|b| *fault == TxnFault::None && snap_pairs(gdn, ple_conv, snap).is_some_and(|k| k == b.key));
        if let Some(b) = batch {
            ops.q4.copy_chunks(stream, &b.restore, b.n)?;
        } else if *fault != TxnFault::SkipGdnRestore {
            for ((m, (c2, s2)), _) in gdn.iter_mut().zip(&snap.gdn).zip(&extra).filter(|(_, e)| !**e) {
                let MixState::Gdn { conv, ssm } = m else {
                    return Err(bad("a QSA state among the GDN slots".into()));
                };
                conv.copy_from_device_async(c2, stream)?;
                ssm.copy_from_device_async(s2, stream)?;
            }
        }
        if batch.is_none() && *fault != TxnFault::SkipPleRestore {
            for (c, c2) in ple_conv.iter_mut().zip(&snap.ple_conv) {
                c.copy_from_device_async(c2, stream)?;
            }
        }
        stream.synchronize()?;
        ple_history.clone_from(&snap.ple_history);
        *pos = u32::try_from(start).map_err(|_| bad(format!("boundary {start}")))?;
        *poisoned = false;
        Ok(())
    }

    /// Host-side inputs of one launch: embedding rows, PLE table rows (advancing the token history), position.
    /// M4-A1: only the launch's rows are built and copied (the kernels read `tokens.len()` rows), so a decode step
    /// no longer moves `tmax` rows. M4-E: PLE rows are read from parts located at load (no name built or looked up
    /// per row), a prefill launch's on up to `readers` threads; the bytes are the same whichever thread read them.
    fn upload(&mut self, tokens: &[u32]) -> Result<()> {
        self.drop_cands();
        // Q4-21 (ASTRAL_Q4_PF_OVERLAP=1): a prefill launch may find its rows built while the previous launch ran; they are used
        // only for the same tokens after the same PLE history, so the bytes copied are those built here otherwise.
        let st = match self.staged.take() {
            Some(s) if s.tokens == tokens && s.hist_in == self.ple_history => s,
            _ => self.prepare(tokens, &self.ple_history)?,
        };
        // Q4-21 (ASTRAL_Q4_PF_PIN=1): rows staged for these tokens were copied after the previous launch, on its stream (nothing
        // writes emb or ple_rows but this function and that copy, and a launch that took the staged rows for other tokens drops them).
        if !st.preloaded {
            let el = st.emb.len();
            self.pin.emb.as_mut_slice()[..el].copy_from_slice(&st.emb);
            self.s.emb.copy_prefix_from_pinned_async(&self.pin.emb, el, &self.stream)?;
            if let Some(b) = &st.ple {
                let pl = b.len();
                self.pin.ple.as_mut_slice()[..pl].copy_from_slice(b);
                self.s.ple_rows.copy_prefix_from_pinned_async(&self.pin.ple, pl, &self.stream)?;
            }
        }
        self.ple_history = st.hist_out;
        let rp = row_positions(self.pos, tokens.len());
        let rl = rp.len();
        self.pin.pos.as_mut_slice()[..rl].copy_from_slice(&rp);
        self.s.pos.copy_prefix_from_pinned_async(&self.pin.pos, rl, &self.stream)
    }

    /// `ASTRAL_Q4_ROW_MAP=1`: maps the embedding table's and the PLE table's files, so that a decode round's rows are copied from the page
    /// cache without system calls; the tables' pages are mapped ahead (false when the kernel cannot: they are then on first use).
    pub fn map_host_tables(&mut self) -> Result<bool> {
        let m = RowMaps::new(&self.w)?;
        let ok = std::iter::once(&m.emb).chain(&m.parts).all(|&(i, at, n)| m.maps[i].populate(at, n));
        self.row_maps = Some(m);
        Ok(ok)
    }

    /// Q4-21 (`ASTRAL_Q4_PLE_WARM=1`; P-E): reads the embedding table and the PLE table once with `threads` readers, so that the
    /// page cache holds them when requests come. [`Self::prepare`] reads their rows at every prefill; after a server load the
    /// page cache held only part of them, and a new text prefilled 3-8 % slower than a repeated one (probes, v3.0.369). Returns
    /// the bytes read.
    pub fn warm_host_tables(&self, threads: usize) -> Result<u64> {
        const PIECE: u64 = 64 << 20;
        let emb = self.w.set.locate(&format!("{PREFIX}embed_tokens.weight")).ok_or_else(|| bad("warm: no embed_tokens".into()))?;
        let mut locs = vec![emb];
        if let Some(p) = self.w.layers.iter().find_map(|l| l.ple.as_ref()) {
            locs.extend(p.parts.iter().cloned());
        }
        let pieces: Vec<(&TensorLoc, u64, u64)> = locs.iter().flat_map(|l| (0..l.tensor().len.div_ceil(PIECE)).map(move |i| (l, i * PIECE, (l.tensor().len - i * PIECE).min(PIECE)))).collect();
        let (set, threads) = (&*self.w.set, threads.clamp(1, 16));
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|k| {
                    let pieces = &pieces;
                    sc.spawn(move || -> Result<()> {
                        let mut buf = vec![0u8; PIECE as usize];
                        for &(l, at, n) in pieces.iter().skip(k).step_by(threads) {
                            set.read_located(l, at, &mut buf[..n as usize])?;
                        }
                        Ok(())
                    })
                })
                .collect();
            hs.into_iter().try_for_each(|h| h.join().map_err(|_| bad("warm reader thread panicked".into()))?)
        })?;
        Ok(pieces.iter().map(|p| p.2).sum())
    }

    /// Q4-24: bytes of the host tables [`Self::prepare`] reads rows of (embedding and PLE): they stay in the page cache, which
    /// the host tier for parked conversations leaves them.
    pub fn host_table_bytes(&self) -> u64 {
        self.host_table_ranges().iter().map(|r| r.2).sum()
    }

    /// Q4-24: where the host tables are: (file, offset, length) of the embedding tensor and of each PLE part.
    pub fn host_table_ranges(&self) -> Vec<(std::path::PathBuf, u64, u64)> {
        let set = &*self.w.set;
        let mut names = vec![format!("{PREFIX}embed_tokens.weight")];
        if let Some(p) = self.w.layers.iter().find_map(|l| l.ple.as_ref()) {
            names.extend(p.parts.iter().map(|l| l.tensor().name.clone()));
        }
        names.iter().filter_map(|n| Some((set.dir().join(set.shard_of(n)?), set.tensor(n)?.offset, set.tensor(n)?.len))).collect()
    }

    /// The host side of [`Self::upload`]: embedding rows and PLE rows of `tokens` after PLE history `hist` (left unchanged;
    /// the history after them is returned in the result).
    fn prepare(&self, tokens: &[u32], hist: &[i64]) -> Result<Staged> {
        let t0 = std::time::Instant::now();
        let s = &self.w.spec;
        let h = s.hidden as usize;
        // ASTRAL_Q4_ROW_MAP=1: a verify's or step's rows from the mapped files (a prefill's many rows stay with the readers).
        let maps = self.row_maps.as_ref().filter(|_| tokens.len() <= self.s.lmax);
        let emb_name = format!("{PREFIX}embed_tokens.weight");
        let mut rows = vec![0u16; tokens.len() * h];
        let mut b = vec![0u8; 2 * h];
        for (i, &t) in tokens.iter().enumerate() {
            if t >= s.vocab {
                return Err(bad(format!("token {t} outside the vocabulary")));
            }
            let row = match maps.and_then(|m| m.row(m.emb, t as usize * 2 * h, 2 * h)) {
                Some(r) => r,
                None => {
                    self.w.set.read_range(&emb_name, t as u64 * 2 * h as u64, &mut b)?;
                    &b
                }
            };
            for (d, c) in rows[i * h..(i + 1) * h].iter_mut().zip(row.as_chunks::<2>().0) {
                *d = u16::from_le_bytes(*c);
            }
        }
        let mut hist_out = hist.to_vec();
        let mut ple = None;
        if let Some(p) = self.w.layers.iter().find_map(|l| l.ple.as_ref()) {
            let toks: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
            let ids = p.hash.ids(&mut hist_out, &toks);
            let d = s.ple.head_dim() as usize;
            let mut bytes = vec![0u8; tokens.len() * s.ple.embed_dim as usize];
            if ids.len() * d != bytes.len() {
                return Err(bad(format!("PLE: {} row ids of {d} bytes for {} tokens of {}", ids.len(), tokens.len(), s.ple.embed_dim)));
            }
            let (parts, rpp, set) = (&p.parts, p.rows_per_part, &*self.w.set);
            let read = |ids: &[i64], out: &mut [u8]| -> Result<()> {
                for (&r, o) in ids.iter().zip(out.chunks_exact_mut(d)) {
                    let (l, row) = usize::try_from(r).ok().and_then(|r| Some((parts.get(r / rpp)?, r % rpp))).ok_or_else(|| bad(format!("PLE row id {r}")))?;
                    match maps.and_then(|m| m.row(*m.parts.get(r as usize / rpp)?, row * d, d)) {
                        Some(b) => o.copy_from_slice(b),
                        None => set.read_located(l, (row * d) as u64, o)?,
                    }
                }
                Ok(())
            };
            let n = p.readers.min(ids.len().div_ceil(PLE_ROWS_PER_READER)).max(1);
            if n == 1 {
                read(&ids, &mut bytes)?;
            } else {
                let per = ids.len().div_ceil(n);
                let read = &read;
                std::thread::scope(|sc| {
                    let hs: Vec<_> = ids.chunks(per).zip(bytes.chunks_mut(per * d)).map(|(i, o)| sc.spawn(move || read(i, o))).collect();
                    hs.into_iter().try_for_each(|h| h.join().map_err(|_| bad("PLE reader thread panicked".into()))?)
                })?;
            }
            ple = Some(bytes);
        }
        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        HOST_ROWS[0].fetch_add(1, Ordering::Relaxed);
        HOST_ROWS[1].fetch_add(ns, Ordering::Relaxed);
        HOST_ROWS[2].fetch_max(ns, Ordering::Relaxed);
        Ok(Staged { tokens: tokens.to_vec(), hist_in: hist.to_vec(), hist_out, emb: rows, ple, preloaded: false })
    }

    /// Runs `tokens` (at most `tmax`) at `pos`; logits for the last `nl` tokens; with `trace`, every
    /// layer's output (and with `teacher`, each layer's input replaced by `teacher(layer)`); with
    /// `dump`, the listed layers' inputs, outputs and kept blocks appended.
    fn launch(&mut self, tokens: &[u32], nl: usize, trace: Option<&mut Trace>, teacher: Option<&dyn Fn(usize) -> Vec<f32>>, dump: Option<&mut [LayerDump]>) -> Result<()> {
        self.launch_queued(tokens, nl, trace, teacher, dump)?;
        self.finish_launch(tokens.len())
    }

    /// Enqueues a launch's uploads, kernels, and optional overlapped prefill preload on `self.stream` without synchronizing.
    /// Leaves `self.poisoned = true` until [`Self::finish_launch`] succeeds.
    fn launch_queued(&mut self, tokens: &[u32], nl: usize, trace: Option<&mut Trace>, teacher: Option<&dyn Fn(usize) -> Vec<f32>>, dump: Option<&mut [LayerDump]>) -> Result<()> {
        let t = tokens.len();
        if t == 0 || t > self.s.tmax || nl > t || nl > self.s.lmax || self.pos as usize + t > self.capacity as usize {
            return Err(bad(format!("launch of {t} tokens at {} (tmax {}, lmax {}, capacity {})", self.pos, self.s.tmax, self.s.lmax, self.capacity)));
        }
        self.usable()?;
        self.settle()?;
        // KV-1: a kernel must not meet an unmapped row (the engine makes room before; this takes free blocks or refuses).
        if !self.reserve_rows(self.pos as usize + t)? {
            return Err(bad(format!("launch of {t} tokens at {}: the block pool has no room", self.pos)));
        }
        // Cleared only when the launch completes: a failure past this point leaves the state undefined.
        self.poisoned = true;
        self.taps_nth += 1;
        self.upload(tokens)?;
        // Q4-20: a launch with logits and nothing traced replays the graph captured for its shape (ASTRAL_Q4_GRAPH=1: one
        // token; 2: also every launch of at most lmax and GRAPH_MAX_TOKENS tokens, as verify steps are).
        let key = (t, nl, self.recording);
        let graphable = self.graph.level > 0
            && (t == 1 || (self.graph.level > 1 && t <= self.s.lmax.min(GRAPH_MAX_TOKENS)))
            && nl == t
            && trace.is_none()
            && teacher.is_none()
            && dump.is_none()
            && self.mtp.is_none()
            && self.lw.is_none();
        if graphable && !self.graph.execs.iter().any(|(k, _)| *k == key) {
            // Nothing runs during a capture: on failure the eager launch below does the work.
            self.capture(key)?;
        }
        match self.graph.execs.iter().find(|(k, _)| graphable && self.graph.level > 0 && *k == key) {
            Some((_, g)) => {
                g.launch(&self.stream)?;
                self.graph.replays += 1;
            }
            None => self.launch_kernels(t, nl, trace, teacher, dump)?,
        }
        // Q4-21 (ASTRAL_Q4_PF_OVERLAP=1): the next prefill launch's rows are built while this one runs (a failure is left to
        // its own upload to report).
        if let Some(next) = self.prefetch.take() {
            self.staged = self.prepare(&next, &self.ple_history).ok();
            // Q4-21 (ASTRAL_Q4_PF_PIN=1): and queued for the device behind this launch's kernels, from page-locked memory (written
            // only here, after the previous launch's synchronize, so no queued copy still reads it).
            if let (Some(st), Some((pe, pp))) = (self.staged.as_mut(), self.pf_pin.as_mut()) {
                let pl = st.ple.as_ref().map_or(0, |b| b.len());
                if st.emb.len() <= pe.len() && pl <= pp.len() {
                    pe.as_mut_slice()[..st.emb.len()].copy_from_slice(&st.emb);
                    self.s.emb.copy_prefix_from_pinned_async(pe, st.emb.len(), &self.stream)?;
                    if let Some(b) = &st.ple {
                        pp.as_mut_slice()[..pl].copy_from_slice(b);
                        self.s.ple_rows.copy_prefix_from_pinned_async(pp, pl, &self.stream)?;
                    }
                    st.preloaded = true;
                }
            }
        }
        Ok(())
    }

    /// Synchronizes `self.stream` after [`Self::launch_queued`] (and any trailing stream-ordered readbacks), advances `self.pos`,
    /// and clears `self.poisoned`.
    fn finish_launch(&mut self, t: usize) -> Result<()> {
        self.stream.synchronize()?;
        self.pos += t as u32;
        self.poisoned = false;
        Ok(())
    }

    /// Q4-20: captures the kernels of a launch of shape `key` (tokens, logits rows, state-only record) as a graph; nothing
    /// runs. A failed capture turns graphs off for this session.
    fn capture(&mut self, key: (usize, usize, bool)) -> Result<()> {
        let recording = std::mem::replace(&mut self.recording, key.2);
        self.stream.begin_capture()?;
        let body = self.launch_kernels(key.0, key.1, None, None, None);
        let end = self.stream.end_capture();
        self.recording = recording;
        match body.and(end) {
            Ok(g) => self.graph.execs.push((key, g)),
            Err(e) => {
                eprintln!("qwen4: graph capture of {} tokens failed, launching eagerly from now on: {e}", key.0);
                self.graph.level = 0;
            }
        }
        Ok(())
    }

    /// Q4-20: captures up front every shape this session replays (one token; with `ASTRAL_Q4_GRAPH=2` and a DFlash2 draft
    /// also each verify of up to lmax tokens and the draft's proposal), so that no step pays for a capture. Nothing runs.
    /// Call it after attaching the draft: its taps are part of the graphs. Returns the number of graphs held.
    pub fn warm_graphs(&mut self) -> Result<usize> {
        // KV-3 (ASTRAL_Q4_LAZY_DRAFT=1, default off, with ASTRAL_Q4_LAZY and a block pool).
        if !self.dlazy && self.merges() && std::env::var_os("ASTRAL_Q4_LAZY_DRAFT").is_some_and(|v| v == "1") {
            let base = self.state_base();
            self.dlazy = self.draft.as_mut().map_or(Ok(false), |d| d.enable_rows(&self.ctx, &self.reg, base))?;
            eprintln!("qwen4 draft: context rows with the next proposal, one for several conversations: {}", self.dlazy);
        }
        if self.graph.level == 0 || self.mtp.is_some() || self.lw.is_some() {
            return Ok(0);
        }
        let spec = self.draft.is_some() && self.graph.level > 1;
        let lazy = spec && self.lazy_on();
        let state_only = spec && !lazy && self.commit_mode == CommitMode::StateOnly;
        if state_only {
            self.record_alloc()?;
        }
        let mut keys = vec![(1, 1, false)];
        if lazy {
            // Shared by every state: captured once.
            // KV-3: with a block pool also those of several conversations' rows.
            let many = if self.merges() { &[1, SEGS_MAX as u32][..] } else { &[1] };
            for key in (0..=self.s.lmax).flat_map(|t| many.iter().flat_map(move |&n| [(t, 0, n), (t, 1, n)])) {
                if self.graph.level > 1 && !self.lazy.as_ref().is_some_and(|z| z.execs.iter().any(|(k, _)| *k == key)) {
                    self.capture_lazy(key)?;
                }
            }
        } else if spec {
            keys.extend((1..=self.s.lmax.min(GRAPH_MAX_TOKENS)).map(|t| (t, t, state_only)));
        }
        for k in keys {
            if self.graph.level > 0 && !self.graph.execs.iter().any(|(e, _)| *e == k) {
                self.capture(k)?;
            }
        }
        if let Some(d) = self.draft.as_mut().filter(|_| spec) {
            match self.taps.as_ref().filter(|_| self.dlazy) {
                Some(tp) => d.warm_rows(&self.ops.gemv, &self.stream, &self.w.lm_head, &tp.cat)?,
                None => d.warm_graph(&self.ops.gemv, &self.stream, &self.w.lm_head)?,
            }
        }
        Ok(self.graph.execs.len() + self.lazy.as_ref().map_or(0, |z| z.execs.len()))
    }

    /// The kernels of [`Self::launch`] after its uploads, on `self.stream` (captured by Q4-20 for one-token launches).
    fn launch_kernels(&mut self, t: usize, nl: usize, mut trace: Option<&mut Trace>, teacher: Option<&dyn Fn(usize) -> Vec<f32>>, mut dump: Option<&mut [LayerDump]>) -> Result<()> {
        let base = self.state_base();
        let Session { w, stream, ops, plan, gdn, qsa, ple_conv, s, capacity, lw, ls, pass, taps, rec, recording, mtp, ahead, lazy, .. } = self;
        // KV-3: a lazy verify's kernels, tables and records (the one it writes, the one before).
        let mut lz = match lazy.as_mut() {
            Some(Lazy { rows, gdn_fuse, attn_fuse, tab, rec: [a, b], last, run: Some(segs), .. }) => {
                Some(((&*rows, *gdn_fuse, attn_fuse.as_ref()), &*tab, *segs, if *last == 1 { (a, &*b) } else { (b, &*a) }))
            }
            _ => None,
        };
        let sp = &w.spec;
        let (h, stn) = (sp.hidden, sp.hc.streams);
        let nt = t as u32;
        let shw = (h * stn) as usize;
        // L4 (ASTRAL_Q4_PF_BF16S=1 / ASTRAL_Q4_PF_F16S=1): a prefill launch on the lazy HC path keeps its streams in 16 bits; nothing may
        // read them on the host or past the layers (no loop, teacher, dump, trace or MTP), and every kernel on that path has a 16-bit form.
        s.xbf = s.xb.is_some()
            && t > 16
            && s.hc_lazy
            && s.hc_irms
            && s.hc_mma
            && s.hc_fuse
            && stn == 4
            && h == 2048
            && ops.q4.fast_small()
            && ops.gemv.p1_prefill().0
            && ops.gemv.bf16_f16()
            && lw.is_none()
            && teacher.is_none()
            && dump.is_none()
            && trace.is_none()
            && mtp.is_none();
        let xbf = s.xbf;
        match s.xb.as_mut().filter(|_| xbf) {
            Some(xb) => ops.q4.embed_streams(stream, &s.emb, xb, h, stn, nt)?,
            None => ops.q4.embed_streams(stream, &s.emb, &mut s.x, h, stn, nt)?,
        }
        s.n_ready = false;
        let mut ple_slot = 0;
        // LQ-PW05: the record's row widths and its next GDN visit.
        let mut gdn_rec = 0usize;
        // Q4-17R: decode and verify launches only (prefill reads its weights once per chunk at full width).
        let mut ahead = ahead.as_mut().filter(|_| t <= 8);
        for (vi, v) in plan.visits.iter().enumerate() {
            let li = v.visit as usize;
            let layer = &w.layers[v.weight_layer as usize];
            if let Some(a) = ahead.as_deref_mut() {
                let head = plan.visits.get(vi + 1).map(|n| &w.layers[n.weight_layer as usize]);
                a.launch(&ops.q4, stream, t, layer, head)?;
            }
            if let Some(f) = teacher
                && li > 0
            {
                stream.synchronize()?;
                let mut v = f(li);
                if v.len() != t * shw {
                    return Err(bad(format!("teacher input of layer {li}: {} values for {t} tokens", v.len())));
                }
                v.resize(s.x.len(), 0.0);
                s.x.copy_from_slice(&v)?;
            }
            // LQ-R01: the input of a core-start visit is the anchor (pass 0) or the previous pass's core
            // exit (later passes), copied here, after a teacher input, so that a teacher-forced visit reads
            // the reference's. An extra pass then enters the core through the workspace entry, and a mixer
            // runs before its layer; both read that exit.
            if let (Some(lw), Some(ls)) = (lw.as_ref(), ls.as_mut()) {
                if v.weight_layer == lw.core.start {
                    let keep = if pass[li] == 0 { &mut ls.anchor } else { &mut ls.exit };
                    keep.copy_range_from_async(0, &s.x, 0, t * shw, stream)?;
                }
                if pass[li] > 0 {
                    if v.weight_layer == lw.core.start {
                        lw.entry(ops, stream, sp, s, ls, pass[li], nt)?;
                    }
                    if let Some(m) = lw.mixers.iter().find(|m| m.layer == v.weight_layer)
                        && lw.fault != LoopFault::NoMix
                    {
                        lw.mix(m, ops, stream, sp, s, ls, pass[li], nt)?;
                    }
                }
            }
            let mut entry = dump.as_deref_mut().and_then(|d| d.iter_mut().find(|e| e.layer == li));
            if let Some(e) = entry.as_deref_mut().filter(|e| !e.kept_only) {
                stream.synchronize()?;
                e.input.extend(s.x.to_vec_range(0, t * shw)?);
            }
            // LQ-R02's negative control `Shared`: an extra-pass visit on its weight layer's trunk state.
            let slot = match lw.as_ref() {
                Some(l) if l.fault == LoopFault::Shared && pass[li] > 0 => plan.visits.iter().find(|u| u.weight_layer == v.weight_layer).map_or(v.state_slot, |u| u.state_slot),
                _ => v.state_slot,
            } as usize;
            let mix = match v.kind {
                LayerKind::Gdn => &mut gdn[slot],
                LayerKind::Qsa => &mut qsa[slot],
            };
            let ple = if v.ple_inject {
                ple_slot += 1;
                Some(&mut ple_conv[ple_slot - 1])
            } else {
                None
            };
            let mut attn_in = entry.as_deref().is_some_and(|e| !e.kept_only).then(Vec::new);
            let tap = match (attn_in.as_mut(), v.tap.filter(|t| t.point == TapPoint::AttnInput), taps.as_mut()) {
                (Some(a), _, _) => TapDst::Host(a),
                (None, Some(t), Some(tp)) => TapDst::Device { buf: &mut tp.cat, col: t.slot as usize * h as usize, stride: tp.stride },
                _ => TapDst::None,
            };
            // Q4-21 (ASTRAL_Q4_HC_IRMS=1): the MLP inject also normalises the next visit's attention streams, unless that visit
            // starts with a PLE inject or the loop / teacher machinery may rewrite the streams in between.
            let next_attn = plan.visits.get(vi + 1).filter(|n| !n.ple_inject && lw.is_none() && teacher.is_none()).map(|n| &w.layers[n.weight_layer as usize].attn_hc);
            // LQ-PW05: a verify in state-only mode keeps the inputs of this visit's in-place state updates (the GDN ones are
            // copied inside layer_forward, before the MoE phase).
            let (gdn_dst, ple_dst) = match (*recording, rec.as_mut()) {
                (true, Some(r)) => {
                    let g = if v.kind == LayerKind::Gdn {
                        gdn_rec += 1;
                        r.gdn.get_mut(gdn_rec - 1).map(|(q, ab)| (q, ab))
                    } else {
                        None
                    };
                    (g, if v.ple_inject { r.ple.get_mut(ple_slot - 1) } else { None })
                }
                _ => (None, None),
            };
            let visit = lz.as_mut().map(|((k, gdn_fuse, attn_fuse), tab, segs, (cur, prev))| {
                if v.kind == LayerKind::Gdn {
                    gdn_rec += 1;
                }
                LazyVisit {
                    k,
                    gdn_fuse: *gdn_fuse,
                    attn_fuse: *attn_fuse,
                    tab,
                    base,
                    segs: *segs,
                    gdn: if v.kind == LayerKind::Gdn { cur.gdn.get_mut(gdn_rec - 1).zip(prev.gdn.get(gdn_rec - 1)) } else { None },
                    ple: if v.ple_inject { cur.ple.get_mut(ple_slot - 1).zip(prev.ple.get(ple_slot - 1)) } else { None },
                }
            });
            s.route_visit = vi;
            layer_forward(ops, stream, sp, layer, mix, ple, s, *capacity, nt, tap, next_attn, gdn_dst, ple_dst, visit)?;
            s.route_visit = ROUTE_LOG_VISITS;
            let is_qsa = matches!(layer.mixer, Mixer::Qsa { .. });
            if let Some(e) = entry {
                stream.synchronize()?;
                if !e.kept_only {
                    e.output.extend(s.x.to_vec_range(0, t * shw)?);
                    e.attn_in.extend(attn_in.unwrap_or_default());
                }
                if is_qsa {
                    e.kept.extend(kept_blocks(s, sp, t)?);
                }
            }
            if let Some(tr) = trace.as_deref_mut() {
                stream.synchronize()?;
                tr.layer_out.push(s.x.to_vec_range(0, t * shw)?);
                tr.router.push(s.rl.to_vec_range(0, t * sp.moe.experts as usize)?);
                if is_qsa {
                    let c = sp.qsa.compress as usize;
                    let p0 = (s.pos.to_vec()?[0]) as usize;
                    let lists = kept_blocks(s, sp, t)?
                        .into_iter()
                        .enumerate()
                        .map(|(j, blocks)| {
                            let p = p0 + j;
                            let mut v: Vec<usize> = blocks.iter().flat_map(|&b| (b as usize * c)..(b as usize * c + c)).collect();
                            v.extend((p + 1) / c * c..=p);
                            v
                        })
                        .collect();
                    tr.kept.push((li, lists));
                }
            }
        }
        // Q4-13M: the final streams of every token (the MTP block's h), before the final mixer.
        if let Some(m) = mtp.as_mut() {
            m.th.copy_range_from_async(0, &s.x, 0, t * shw, stream)?;
        }
        // Final mixer and the LM head for the last nl tokens.
        if nl > 0 {
            let fh = &w.final_hc;
            match s.xb.as_ref().filter(|_| xbf) {
                Some(xb) => ops.q4.rms_groups(stream, xb, shw, &fh.norm, &mut s.n, shw, h, stn, sp.rms_eps as f32, nt)?,
                None => ops.q4.rms_groups(stream, &s.x, shw, &fh.norm, &mut s.n, shw, h, stn, sp.rms_eps as f32, nt)?,
            }
            mm(ops, stream, &fh.dz, &s.n, &mut s.dz, t, &s.zero_ids)?;
            ops.q4.hc_mix(stream, &s.n, &s.dz, fh.dz.n as usize, &fh.up, sp.hc.lowrank, &mut s.inp, None, stn, h, nt)?;
            let last = s.inp.view((t - nl) * h as usize, nl * h as usize)?;
            mm(ops, stream, &w.lm_head, &last, &mut s.logits, nl, &s.zero_ids)?;
        }
        if let Some(a) = ahead {
            a.join(stream)?;
        }
        Ok(())
    }

    /// The prompt in launches of `tmax`; returns the logits after its last token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill_chunks(tokens, &[], |_| false, |_, _| Ok(()))?;
        self.s.logits.to_vec_range(0, self.w.spec.vocab as usize)
    }

    /// Q4-15: [`Session::prefill`] asking `stop` before each launch; None when it stopped part-way (the
    /// session then holds part of the prompt: reset() it).
    pub fn prefill_until(&mut self, tokens: &[u32], stop: impl Fn() -> bool) -> Result<Option<Vec<f32>>> {
        self.prefill_until_marked(tokens, &[], |_| stop(), |_, _| Ok(()))
    }

    /// Q4-15: [`Session::prefill_greedy`] asking `stop` before each launch, as [`Session::prefill_until`].
    pub fn prefill_greedy_until(&mut self, tokens: &[u32], stop: impl Fn() -> bool) -> Result<Option<u32>> {
        self.prefill_greedy_until_marked(tokens, &[], |_| stop(), |_, _| Ok(()))
    }

    /// Q4-21: [`Session::prefill_until`] calling `on_mark(self, o)` once the first `o` tokens are in, for each `o` of
    /// `marks` (ascending, inside the prompt, multiples of tmax), between launches: one pass, so the next launch's rows are
    /// still built ahead (PF_OVERLAP) and nothing waits for the logits of a mark. `stop(done)` receives the exact number of
    /// tokens already prefilled before each launch.
    pub fn prefill_until_marked(&mut self, tokens: &[u32], marks: &[usize], stop: impl Fn(usize) -> bool, on_mark: impl FnMut(&mut Self, usize) -> Result<()>) -> Result<Option<Vec<f32>>> {
        if !self.prefill_chunks(tokens, marks, stop, on_mark)? {
            return Ok(None);
        }
        Ok(Some(self.s.logits.to_vec_range(0, self.w.spec.vocab as usize)?))
    }

    /// Q4-21: [`Session::prefill_greedy_until`] with marks, as [`Session::prefill_until_marked`].
    pub fn prefill_greedy_until_marked(&mut self, tokens: &[u32], marks: &[usize], stop: impl Fn(usize) -> bool, on_mark: impl FnMut(&mut Self, usize) -> Result<()>) -> Result<Option<u32>> {
        if !self.prefill_chunks(tokens, marks, stop, on_mark)? {
            return Ok(None);
        }
        Ok(Some(self.greedy_rows(1)?[0]))
    }

    /// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): [`Session::prefill_until_marked`] leaving the logits on the device ([`Session::cand_rows`] or
    /// [`Session::logits_row`] read them). False when `stop(done)` halted the prefill.
    pub fn prefill_launch_until(&mut self, tokens: &[u32], stop: impl Fn(usize) -> bool) -> Result<bool> {
        self.prefill_chunks(tokens, &[], stop, |_, _| Ok(()))
    }

    /// The prompt in launches of `tmax`; false when `stop(done)` said so before one (with `done` tokens already prefilled).
    /// `on_mark` runs after the launch that ends at each offset of `marks`. Marks are multiples of `tmax` except perhaps the last
    /// (Q4-21 ASTRAL_Q4_REUSE_END_IN): the launches then restart there, the tokens after it in launches of `tmax` of their own.
    fn prefill_chunks(&mut self, tokens: &[u32], marks: &[usize], stop: impl Fn(usize) -> bool, mut on_mark: impl FnMut(&mut Self, usize) -> Result<()>) -> Result<bool> {
        let mut run = self.prefill_start(tokens, marks)?;
        while !run.is_done() {
            if stop(run.done()) {
                self.staged = None;
                return Ok(false);
            }
            if let Some(o) = self.prefill_next(&mut run)? {
                let r = on_mark(self, o);
                if r.is_err() {
                    self.staged = None;
                }
                r?;
            }
        }
        Ok(true)
    }

    /// KV-2: the launches of [`Session::prefill_until_marked`] for `tokens` and `marks`, to be made one at a time
    /// ([`Session::prefill_next`]).
    pub fn prefill_start(&self, tokens: &[u32], marks: &[usize]) -> Result<PrefillRun> {
        let mut run = PrefillRun::plan(tokens, marks, self.s.tmax, self.pos as usize)?;
        // Q4-21 (DFEED_TAIL): the draft is fed only the rows a proposal at the next stop (a mark or the end) reads, the last
        // window + block before it: a launch before them is not fed, the launch holding their start from there on.
        run.need = self.draft.as_ref().filter(|_| self.dfeed_tail).map(|d| d.ctx_rows());
        // Q4-21 (`ASTRAL_Q4_DFEED_LAST=1`, with DFEED_TAIL): the draft is fed only before the last mark and the end, not before
        // the earlier marks: a request resuming from one of those finds a stale draft window, which costs acceptance (never
        // output) until its own prefill refills it.
        run.last = std::env::var_os("ASTRAL_Q4_DFEED_LAST").is_some_and(|v| v == "1");
        // Q4-21 (`ASTRAL_Q4_PF_NL0=1`, default off): only the last launch runs the final mixer and the LM head (nothing reads
        // an earlier launch's logits).
        run.nl0 = std::env::var_os("ASTRAL_Q4_PF_NL0").is_some_and(|v| v == "1");
        Ok(run)
    }

    /// KV-2: the next launch of `run` on the state it was started on; Some(o) when it ended at the mark `o`. After the last one the
    /// logits of the prompt's last token are there ([`Session::greedy_last`], [`Session::logits_row`]).
    pub fn prefill_next(&mut self, run: &mut PrefillRun) -> Result<Option<usize>> {
        let Some(&to) = run.ends.get(run.at) else { return Err(bad("a launch past the prefill's end".into())) };
        let from = run.done();
        if self.pos as usize != run.start + from {
            return Err(bad(format!("prefill launch at {} on a state at {}", run.start + from, self.pos)));
        }
        let stop_at = if run.last && run.next < run.marks.len() { run.marks.len() - 1 } else { run.next };
        let upto = run.start + run.marks.get(stop_at).copied().unwrap_or(run.tokens.len());
        self.prefetch = run.ends.get(run.at + 1).filter(|_| self.pf_overlap).map(|&e| run.tokens[to..e].to_vec());
        let first = run.need.map_or(0, |n| upto.saturating_sub(n).saturating_sub(self.pos as usize));
        self.dfeed_skip = first >= to - from;
        self.dfeed_first = first.min(to - from);
        let nl = if run.nl0 && run.at + 1 < run.ends.len() { 0 } else { 1 };
        let r = self.plain(&run.tokens[from..to], nl, None, None, None);
        self.dfeed_skip = false;
        self.dfeed_first = 0;
        self.prefetch = None;
        if r.is_err() {
            self.staged = None;
        }
        r?;
        run.advance()
    }

    /// KV-2: rows built ahead for a prefill launch that will not come.
    pub fn drop_staged(&mut self) {
        self.staged = None;
    }

    /// Q4-14: the greedy choice after the last launch's prompt.
    pub fn greedy_last(&mut self) -> Result<u32> {
        Ok(self.greedy_rows(1)?[0])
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

    /// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): the sampling candidates of the last launch's first `rows` logits rows, found on the device
    /// (`astral_q4_sample_cand`): per row its largest finite logit and every finite (index, logit) within `span` of it, in no
    /// fixed order. A row with more than [`SAMPLE_CAP`] of them: with `top_k` > 0 its span is narrowed (bisection, at most
    /// [`SAMPLE_TRIES`] launches) until it holds between top_k and SAMPLE_CAP, which contain its top_k exactly (every logit at or
    /// above the k-th largest); otherwise, or when no span fits, None (read the row with [`Session::logits_row`]).
    pub fn cand_rows(&mut self, rows: usize, span: f32, top_k: usize) -> Result<Vec<(f32, Option<Vec<(u32, f32)>>)>> {
        if self.s.sample_sel {
            return self.cand_rows_sel(rows, span, top_k);
        }
        let v = self.w.spec.vocab as usize;
        let lmax = self.s.lmax.max(rows);
        if self.s.cand.as_ref().is_none_or(|b| b.spans.len() < rows) {
            self.s.cand = Some(Cand {
                buf: DeviceBuffer::zeroed(&self.ctx, 2 * lmax * (1 + SAMPLE_CAP))?,
                spans: DeviceBuffer::zeroed(&self.ctx, lmax)?,
                spans_pin: PinnedBuffer::zeroed(&self.ctx, lmax)?,
                head_pin: PinnedBuffer::zeroed(&self.ctx, 2 * lmax)?,
                body_pin: PinnedBuffer::zeroed(&self.ctx, 2 * lmax * SAMPLE_CAP)?,
            });
        }
        let c = self.s.cand.as_mut().ok_or_else(|| bad("cand_rows: no buffer".into()))?;
        let mut out: Vec<Option<(f32, Option<Vec<(u32, f32)>>)>> = vec![None; rows];
        let (mut lo, mut hi, mut cur) = (vec![0.0f32; rows], vec![span; rows], vec![span; rows]);
        let mut ready = Vec::with_capacity(rows);
        for t in 0..SAMPLE_TRIES {
            let sp = c.spans_pin.as_mut_slice();
            sp[..rows].fill(-1.0f32);
            for r in (0..rows).filter(|&r| out[r].is_none()) {
                sp[r] = cur[r];
            }
            c.spans.copy_prefix_from_pinned_async(&c.spans_pin, rows, &self.stream)?;
            self.ops.q4.sample_cand(&self.stream, &self.s.logits, v as u32, v, &c.spans, SAMPLE_CAP as u32, &mut c.buf, rows as u32)?;
            c.buf.copy_range_to_pinned_async(0, 2 * rows, &mut c.head_pin, 0, &self.stream)?;
            self.stream.synchronize()?;
            let head = c.head_pin.as_slice();
            ready.clear();
            let mut need_body = false;
            for r in 0..rows {
                if out[r].is_some() {
                    continue;
                }
                let (max, n) = (f32::from_bits(head[2 * r]), head[2 * r + 1] as usize);
                if n <= SAMPLE_CAP && (t == 0 || n >= top_k) {
                    if n == 0 {
                        out[r] = Some((max, Some(Vec::new())));
                    } else {
                        c.buf.copy_range_to_pinned_async(2 * rows + 2 * SAMPLE_CAP * r, 2 * n, &mut c.body_pin, 2 * SAMPLE_CAP * r, &self.stream)?;
                        ready.push((r, max, n));
                        need_body = true;
                    }
                } else if top_k == 0 || t + 1 == SAMPLE_TRIES {
                    out[r] = Some((max, None));
                } else {
                    if n > SAMPLE_CAP {
                        hi[r] = cur[r];
                    } else {
                        lo[r] = cur[r];
                    }
                    cur[r] = if lo[r] == 0.0 { hi[r] / 4.0 } else { 0.5 * (lo[r] + hi[r]) };
                }
            }
            if need_body {
                self.stream.synchronize()?;
                let body = c.body_pin.as_slice();
                for &(r, max, n) in &ready {
                    let off = 2 * SAMPLE_CAP * r;
                    out[r] = Some((max, Some(body[off..off + 2 * n].as_chunks::<2>().0.iter().map(|p| (p[0], f32::from_bits(p[1]))).collect())));
                }
            }
            if out.iter().all(Option::is_some) {
                break;
            }
        }
        out.into_iter().map(|o| o.ok_or_else(|| bad("cand_rows: a row left open".into()))).collect()
    }

    /// S4-a (`ASTRAL_Q4_SAMPLE_SEL`, default on; `=0` disables): [`Session::cand_rows`] in one launch sequence, one synchronize and two copies. A row
    /// over SAMPLE_CAP keeps, with top_k > 0, every logit at or above its top_k-th largest (the bisection's sets hold them too,
    /// so the ordered top_k is the same); the rows that still do not fit come back None.
    fn cand_rows_sel(&mut self, rows: usize, span: f32, top_k: usize) -> Result<Vec<RowCands>> {
        let ahead = self.s.cand_sel.as_mut().and_then(|b| b.ahead.take());
        if ahead != Some((rows, span.to_bits(), top_k)) {
            self.cand_launch(rows, span, top_k)?;
            self.stream.synchronize()?;
        }
        let b = self.s.cand_sel.as_mut().ok_or_else(|| bad("cand_rows_sel: no buffer".into()))?;
        let words = |host: &[u8], from: usize, n: usize| host[4 * from..4 * (from + n)].as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect::<Vec<_>>();
        let head = words(b.host.as_slice(), 0, 3 * rows);
        let heads = head.as_chunks::<3>().0;
        let total: usize = heads.iter().filter(|h| h[1] != u32::MAX).map(|h| h[1] as usize).sum();
        let body = if total <= CAND_PAIRS {
            words(b.host.as_slice(), 3 * rows, 2 * total)
        } else {
            let need = 2 * total;
            if b.body_pin.as_ref().is_none_or(|p| p.len() < need) {
                b.body_pin = Some(PinnedBuffer::zeroed(&self.ctx, (2 * b.rows * SAMPLE_CAP).max(need))?);
            }
            let bp = b.body_pin.as_mut().ok_or_else(|| bad("cand_rows_sel: no body_pin".into()))?;
            b.out.copy_range_to_pinned_async(3 * rows, need, bp, 0, &self.stream)?;
            self.stream.synchronize()?;
            bp.as_slice()[..need].to_vec()
        };
        heads
            .iter()
            .map(|h| {
                let max = f32::from_bits(h[0]);
                if h[1] == u32::MAX {
                    return Ok((max, None));
                }
                let (o, n) = (h[2] as usize, h[1] as usize);
                let pairs = body.get(2 * o..2 * (o + n)).ok_or_else(|| bad(format!("cand_rows_sel: {n} candidates at {o} of {total}")))?;
                Ok((max, Some(pairs.as_chunks::<2>().0.iter().map(|p| (p[0], f32::from_bits(p[1]))).collect())))
            })
            .collect()
    }

    /// The kernels of [`Session::cand_rows_sel`] on the last launch's rows and the copy of their first results, on the stream.
    fn cand_launch(&mut self, rows: usize, span: f32, top_k: usize) -> Result<()> {
        let v = self.w.spec.vocab as usize;
        if self.s.cand_sel.as_ref().is_none_or(|b| b.rows < rows) {
            let n = self.s.lmax.max(rows);
            self.s.cand_sel = Some(CandSel {
                sel: DeviceBuffer::zeroed(&self.ctx, astral_kernels::qwen4::sample_sel_scratch(n))?,
                out: DeviceBuffer::zeroed(&self.ctx, n * (3 + 2 * SAMPLE_CAP))?,
                host: PinnedBuffer::zeroed(&self.ctx, 4 * (3 * n + 2 * CAND_PAIRS))?,
                body_pin: None,
                rows: n,
                ahead: None,
            });
        }
        let CandSel { sel, out, host, .. } = self.s.cand_sel.as_mut().ok_or_else(|| bad("cand_launch: no buffer".into()))?;
        let k = u32::try_from(top_k).unwrap_or(u32::MAX);
        self.ops.q4.sample_sel(&self.stream, &self.s.logits, v as u32, v, span, SAMPLE_CAP as u32, k, &mut *sel, &mut *out, rows as u32)?;
        out.copy_range_to_host_async(0, 3 * rows + 2 * CAND_PAIRS.min(rows * SAMPLE_CAP), host, 0, &self.stream)
    }

    /// The next verify's rows will be asked for their candidates within `span` ([`Session::cand_rows`] with the same span and top_k):
    /// with `ASTRAL_Q4_CAND_AHEAD=1` a lazy verify selects them behind its own kernels. A hint: the candidates are the same without it.
    pub fn expect_cands(&mut self, span: f32, top_k: usize) {
        self.s.cand_ask = (self.s.cand_ahead && self.s.sample_sel).then_some((span, top_k));
    }

    /// Launches what [`Session::expect_cands`] asked for behind a verify of `rows` rows.
    fn cands_ahead(&mut self, rows: usize) -> Result<()> {
        if let Some((span, k)) = self.s.cand_ask.take() {
            self.cand_launch(rows, span, k)?;
            if let Some(b) = self.s.cand_sel.as_mut() {
                b.ahead = Some((rows, span.to_bits(), k));
            }
        }
        Ok(())
    }

    /// A selection launched ahead is of the launch before: not for the next one's rows.
    fn drop_cands(&mut self) {
        if let Some(b) = self.s.cand_sel.as_mut() {
            b.ahead = None;
        }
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

/// The kept blocks of the last QSA launch, per token, ascending.
fn kept_blocks(s: &Scratch, sp: &Qwen4Spec, t: usize) -> Result<Vec<Vec<u32>>> {
    if s.alias {
        return Err(bad("kept-block traces need ASTRAL_Q4_SCRATCH_ALIAS=0 (the MoE phase reuses the indexer's memory)".into()));
    }
    let kb = sp.qsa.block_topk() as usize;
    let (kept, nk) = (s.kept.to_vec_range(0, t * kb)?, s.nkept.to_vec_range(0, t)?);
    (0..t)
        .map(|j| {
            let n = usize::try_from(nk[j]).ok().filter(|&n| n <= kb).ok_or_else(|| bad(format!("kept count {}", nk[j])))?;
            let mut v: Vec<u32> = kept[j * kb..j * kb + n].iter().map(|&b| b as u32).collect();
            v.sort_unstable();
            Ok(v)
        })
        .collect()
}

/// `y = W x` for `nt` rows (f32 activations, f32 accumulation).
/// The first index of the largest logit (a NaN never wins; nothing above -inf gives 0), as the CLI's `argmax`.
fn first_max(l: &[f32]) -> u32 {
    l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

fn mm(ops: &Ops, st: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, y: &mut impl astral_gpu::DevMut<f32>, nt: usize, zero_ids: &DeviceBuffer<i32>) -> Result<()> {
    // Q4-14d (P1, opt-in): a prefill launch of a BF16 matrix on tensor cores.
    if nt > 8 && ops.gemv.p1_prefill().0 && Gemv::tf32_fits(m, m.k) {
        return ops.gemv.launch_tf32(st, m, x, m.k, y, nt as u32);
    }
    // L4 (ASTRAL_Q4_DENSE_TC_MIN=m, B class, default 8: off): a verify of more than m (at most 8) tokens runs its six-bit dense
    // matrices (ASTRAL_Q4_DENSE_Q6) on tensor cores (astral_gemv_q6_mma, f16 activations), so its rows no longer carry plain
    // decode's bits.
    if nt > 1 && nt <= 8 && nt > dense_tc_min() && m.q6 && m.k.is_multiple_of(32) {
        return ops.gemv.launch_q6_mma(st, m, x, m.k, y, nt as u32);
    }
    // L4 (ASTRAL_Q4_BF16_TC_MIN=m, B class, default 8: off): a verify of more than m (at most 8) tokens runs its bf16 matrices of
    // at least 4096 columns (the HC dz projections) on tensor cores (astral_gemv_bf16_mma, f16 activations).
    if nt > 1 && nt <= 8 && nt > bf16_tc_min() && m.k >= 4096 && Gemv::bf16_mma_fits(m, x, m.k) {
        return ops.gemv.launch_bf16_mma(st, m, x, m.k, y, nt as u32);
    }
    ops.gemv.launch_ids(st, m, x, m.k, y, &zero_ids.view(0, nt)?)
}

/// L4: `ASTRAL_Q4_BF16_TC_MIN` (default 8, read once).
fn bf16_tc_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ASTRAL_Q4_BF16_TC_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// L4: `ASTRAL_Q4_DENSE_TC_MIN` (default 8, read once).
fn dense_tc_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("ASTRAL_Q4_DENSE_TC_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// One gated-residual step: normalise the streams, mix them into `s.inp` (appended to `tap` when
/// given: dumps only, it synchronises the stream), run `sub` (which leaves its output in `s.o`),
/// inject it back.
#[allow(clippy::too_many_arguments)]
fn hc_step(ops: &Ops, st: &Stream, sp: &Qwen4Spec, hc: &Hc, s: &mut Scratch, nt: u32, tap: TapDst<'_>, next: Option<&Hc>, sub: impl FnOnce(&mut Scratch) -> Result<()>) -> Result<()> {
    let (h, stn) = (sp.hidden, sp.hc.streams);
    let shw = (h * stn) as usize;
    // Q4-21 (ASTRAL_Q4_HC_IRMS=1): the previous step's inject already left this step's normalised streams in `n`.
    let ready = std::mem::take(&mut s.n_ready);
    // Q4-21 (ASTRAL_Q4_HC_LAZY=1): the previous inject left x and its rows' 1 / rms (hinv), and n holds nothing.
    let lazy = std::mem::take(&mut s.n_lazy) && ready;
    let want = std::mem::take(&mut s.mixq_want);
    (s.mixq_fill, s.mixq_qx) = (None, false);
    // L4 (ASTRAL_Q4_PF_BF16S=1 / ASTRAL_Q4_PF_F16S=1): the launch's 16-bit streams, where it keeps them.
    let xbf = s.xbf;
    if !ready {
        match s.xb.as_ref().filter(|_| xbf) {
            Some(xb) => ops.q4.rms_groups(st, xb, shw, &hc.norm, &mut s.n, shw, h, stn, sp.rms_eps as f32, nt)?,
            None => ops.q4.rms_groups(st, &s.x, shw, &hc.norm, &mut s.n, shw, h, stn, sp.rms_eps as f32, nt)?,
        }
    }
    if lazy {
        match s.xb.as_ref().filter(|_| xbf) {
            Some(xb) => ops.gemv.launch_bf16_norm(st, &hc.dz, xb, &s.hinv, &hc.norm, &mut s.dz, nt)?,
            None => ops.gemv.launch_bf16_norm(st, &hc.dz, &s.x, &s.hinv, &hc.norm, &mut s.dz, nt)?,
        }
    } else {
        mm(ops, st, &hc.dz, &s.n, &mut s.dz, nt as usize, &s.zero_ids)?;
    }
    if nt > s.hc_min && s.hc_mma {
        // Q4-21 (P1): the dot products of the mix on tensor cores (L4: from hc_min + 1 tokens).
        let r = sp.hc.lowrank;
        ops.q4.hc_prep(st, &s.dz, hc.dz.n as usize, &mut s.hca, Some(&mut s.inj), r, stn, nt)?;
        if s.hc_fuse && stn == 4 {
            // Q4-21 (ASTRAL_Q4_MIX_Q=1): quantise inp in the same kernel where layer_forward asked for it.
            match want {
                Some(MixQ::Ws) => {
                    let (up, hca, x, xb, hinv, nw, n, inp) = (&hc.up, &s.hca, &s.x, s.xb.as_ref().filter(|_| xbf), &s.hinv, &hc.norm, &s.n, &mut s.inp);
                    s.mixq_fill = Some(ops.gemv.s8_fill(h, nt, |q| match (lazy, xb) {
                        (true, Some(xb)) => ops.gemv.hc_mix_mma_norm_into(st, up, hca, xb, hinv, nw, inp, r, nt, q),
                        (true, None) => ops.gemv.hc_mix_mma_norm_into(st, up, hca, x, hinv, nw, inp, r, nt, q),
                        (false, _) => ops.gemv.hc_mix_mma_into(st, up, hca, n, inp, h, r, nt, q),
                    })?);
                }
                Some(MixQ::Qx) => {
                    let q = s.p1.as_mut().ok_or_else(|| bad("P1 MoE buffers missing".into()))?;
                    match (lazy, s.xb.as_ref().filter(|_| xbf)) {
                        (true, Some(xb)) => ops.gemv.hc_mix_mma_norm_into(st, &hc.up, &s.hca, xb, &s.hinv, &hc.norm, &mut s.inp, r, nt, &mut q.qx)?,
                        (true, None) => ops.gemv.hc_mix_mma_norm_into(st, &hc.up, &s.hca, &s.x, &s.hinv, &hc.norm, &mut s.inp, r, nt, &mut q.qx)?,
                        (false, _) => ops.gemv.hc_mix_mma_into(st, &hc.up, &s.hca, &s.n, &mut s.inp, h, r, nt, &mut q.qx)?,
                    }
                    s.mixq_qx = true;
                }
                None if lazy => match s.xb.as_ref().filter(|_| xbf) {
                    Some(xb) => ops.gemv.hc_mix_mma_norm(st, &hc.up, &s.hca, xb, &s.hinv, &hc.norm, &mut s.inp, r, nt)?,
                    None => ops.gemv.hc_mix_mma_norm(st, &hc.up, &s.hca, &s.x, &s.hinv, &hc.norm, &mut s.inp, r, nt)?,
                },
                None => ops.gemv.hc_mix_mma(st, &hc.up, &s.hca, &s.n, &mut s.inp, h, r, nt)?,
            }
        } else {
            ops.gemv.launch_tf32_bf16(st, &hc.up, stn * h, r, &s.hca, r, &mut s.hcd, nt)?;
            ops.q4.hc_comb(st, &s.n, &s.hcd, &mut s.inp, stn, h, nt)?;
        }
    } else {
        ops.q4.hc_mix(st, &s.n, &s.dz, hc.dz.n as usize, &hc.up, sp.hc.lowrank, &mut s.inp, Some(&mut s.inj), stn, h, nt)?;
    }
    match tap {
        TapDst::None => {}
        TapDst::Host(a) => {
            st.synchronize()?;
            a.extend(s.inp.to_vec_range(0, nt as usize * h as usize)?);
        }
        TapDst::Device { buf, col, stride } => {
            let len = buf.len() - col;
            ops.q4.copy_cols(st, &s.inp, h as usize, &mut buf.view_mut(col, len)?, stride, h, nt)?;
        }
    }
    debug_assert!(hc.inject);
    if lazy && !(nt > 16 && s.hc_mma && s.hc_fuse && stn == 4) {
        return Err(bad("qwen4 hc_step: lazy normalised streams without the fused mix".to_string()));
    }
    sub(s)?;
    let nx = next.filter(|_| s.hc_irms);
    // Q4-21 (ASTRAL_Q4_HC_LAZY=1): only where the next step takes the fused mix and the f16 BF16 GEMM for its dz.
    let lazy_ok = nx.is_some_and(|nx| {
        s.hc_lazy
            && nt > 16
            && s.hc_mma
            && s.hc_fuse
            && stn == 4
            && h == 2048
            && ops.gemv.p1_prefill().0
            && ops.gemv.bf16_f16()
            && nx.dz.ty == GemvType::Bf16
            && nx.dz.k == stn * h
            && Gemv::tf32_fits(&nx.dz, nx.dz.k)
    });
    // Q4-21 (ASTRAL_Q4_COMB_INJ=1): the MoE's deferred combine, fused into the lazy inject or run here into `o`.
    if let Some((k, off, sgw)) = s.comb_defer.take() {
        let sg = s.sgu.view(off, s.sgu.len() - off)?;
        let eps = sp.rms_eps as f32;
        // L4 (ASTRAL_Q4_PF_Y16=1): the MoE stored y in f16.
        let y16 = std::mem::take(&mut s.y16_now);
        let fused = lazy_ok
            && match (s.xb.as_mut().filter(|_| xbf), y16) {
                (Some(xb), true) => ops.q4.moe_combine_inject_inv(st, xb, &s.y.view_as::<u16>()?, &s.rw, k, &s.sy, &sg, sgw, &s.inj, &mut s.hinv, stn, h, eps, nt)?,
                (Some(xb), false) => ops.q4.moe_combine_inject_inv(st, xb, &s.y, &s.rw, k, &s.sy, &sg, sgw, &s.inj, &mut s.hinv, stn, h, eps, nt)?,
                (None, true) => return Err(bad("qwen4 hc_step: f16 y (ASTRAL_Q4_PF_Y16) without 16-bit streams".to_string())),
                (None, false) => ops.q4.moe_combine_inject_inv(st, &mut s.x, &s.y, &s.rw, k, &s.sy, &sg, sgw, &s.inj, &mut s.hinv, stn, h, eps, nt)?,
            };
        if fused {
            (s.n_ready, s.n_lazy) = (true, true);
            return Ok(());
        }
        if y16 {
            ops.q4.moe_combine(st, &s.y.view_as::<u16>()?, &s.rw, k, &s.sy, &sg, sgw, &mut s.o, h, nt)?;
        } else {
            ops.q4.moe_combine(st, &s.y, &s.rw, k, &s.sy, &sg, sgw, &mut s.o, h, nt)?;
        }
    }
    if let Some(nx) = nx {
        let eps = sp.rms_eps as f32;
        let done = lazy_ok
            && match s.xb.as_mut().filter(|_| xbf) {
                Some(xb) => ops.q4.hc_inject_inv(st, xb, &s.o, &s.inj, &mut s.hinv, stn, h, eps, nt)?,
                None => ops.q4.hc_inject_inv(st, &mut s.x, &s.o, &s.inj, &mut s.hinv, stn, h, eps, nt)?,
            };
        if done {
            (s.n_ready, s.n_lazy) = (true, true);
            return Ok(());
        }
        if xbf {
            return Err(bad("qwen4 hc_step: 16-bit streams (ASTRAL_Q4_PF_BF16S / PF_F16S) off the lazy inject".to_string()));
        }
        if ops.q4.hc_inject_rms(st, &mut s.x, &s.o, &s.inj, &nx.norm, &mut s.n, stn, h, sp.rms_eps as f32, nt)? {
            (s.n_ready, s.n_lazy) = (true, false);
            return Ok(());
        }
    }
    match s.xb.as_mut().filter(|_| xbf) {
        Some(xb) => ops.q4.hc_inject(st, xb, &s.o, &s.inj, stn, h, nt),
        None => ops.q4.hc_inject(st, &mut s.x, &s.o, &s.inj, stn, h, nt),
    }
}

/// `attn_in`: where the attention input goes (see [`hc_step`]).
#[allow(clippy::too_many_arguments)]
fn layer_forward(
    ops: &Ops,
    st: &Stream,
    sp: &Qwen4Spec,
    l: &Layer,
    mix: &mut MixState,
    ple: Option<&mut DeviceBuffer<f32>>,
    s: &mut Scratch,
    capacity: u32,
    nt: u32,
    attn_in: TapDst<'_>,
    next_attn: Option<&Hc>,
    gdn_rec: Option<(&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>)>,
    ple_rec: Option<&mut DeviceBuffer<f32>>,
    mut lz: Option<LazyVisit<'_>>,
) -> Result<()> {
    let (h, stn) = (sp.hidden, sp.hc.streams);
    let (shw, t) = ((h * stn) as usize, nt as usize);
    let eps = sp.rms_eps as f32;
    if let Some(cst) = ple {
        let p = l.ple.as_ref().ok_or_else(|| bad("a PLE visit on a layer without PLE weights".into()))?;
        let e = sp.ple.embed_dim as usize;
        ops.q4.fp8_rows(st, &s.ple_rows, &mut s.em, p.scale, t * e)?;
        // Q4-21: the key and the gated rows live in `n` and `y`, which hold nothing between layers (hc_step rewrites `n`
        // before reading it, the MoE `y`), so the PLE keeps no buffers of its own besides `value` and `line`.
        mm(ops, st, &p.key, &s.em, &mut s.n, t, &s.zero_ids)?;
        mm(ops, st, &p.value, &s.em, &mut s.value, t, &s.zero_ids)?;
        let xbf = s.xbf;
        // L4 (ASTRAL_Q4_REC_DIRECT=1): the gate writes the conv input straight into the record.
        let mut kept = None;
        let (line, copy_to): (&mut DeviceBuffer<f32>, Option<&mut DeviceBuffer<f32>>) = match (lz.as_mut().and_then(|z| z.ple.take()), ple_rec) {
            (Some((cur, prev)), _) => {
                kept = Some(prev);
                (cur, None)
            }
            (None, Some(r)) if s.rec_direct => (r, None),
            (None, other) => (&mut s.line, other),
        };
        match s.xb.as_ref().filter(|_| xbf) {
            Some(xb) => ops.q4.ple_gate(st, &s.n, xb, &s.value, &p.nk, &p.nq, &p.nc, &mut s.y, &mut *line, stn, h, eps, nt)?,
            None => ops.q4.ple_gate(st, &s.n, &s.x, &s.value, &p.nk, &p.nq, &p.nc, &mut s.y, &mut *line, stn, h, eps, nt)?,
        }
        match (lz.as_ref(), kept) {
            (Some(z), Some(prev)) => z.k.ple_conv(st, &mut s.y, &*line, prev, z.tab, StateOff::of(cst, z.base)?, &p.conv, stn * h, sp.ple.conv_kernel, sp.ple.dilation, nt, z.segs)?,
            _ => ops.q4.ple_conv(st, &mut s.y, &*line, cst, &p.conv, stn * h, sp.ple.conv_kernel, sp.ple.dilation, nt)?,
        }
        // LQ-PW05: a state-only verify keeps the conv input (in this phase: ASTRAL_Q4_SCRATCH_ALIAS reuses `line` later).
        if let Some(r) = copy_to {
            r.copy_range_from_async(0, &*line, 0, t * shw, st)?;
        }
        match s.xb.as_mut().filter(|_| xbf) {
            Some(xb) => ops.q4.add(st, xb, &s.y, t * shw)?,
            None => ops.q4.add(st, &mut s.x, &s.y, t * shw)?,
        }
    }
    // Q4-21 (ASTRAL_Q4_MIX_Q=1): the attention step's mix quantises for the mixer's input projection where mm takes the per-32
    // int8 GEMM (and the step takes the fused mix: hc_step quantises only there).
    let fused_mix = s.mix_q && nt > 16 && s.hc_mma && s.hc_fuse && stn == 4 && ops.gemv.p1_prefill().0;
    let first = match &l.mixer {
        Mixer::Gdn { wqkvz, .. } => wqkvz,
        Mixer::Qsa { wqkvi, .. } => wqkvi,
    };
    s.mixq_want = (fused_mix && first.k == h && ops.gemv.s8_per32(first, nt)).then_some(MixQ::Ws);
    hc_step(ops, st, sp, &l.attn_hc, s, nt, attn_in, Some(&l.mlp_hc), |s| match (&l.mixer, mix) {
        (Mixer::Gdn { wqkvz, wab, conv, neg_a, dt_bias, norm, out }, MixState::Gdn { conv: cst, ssm }) => {
            let g = &sp.gdn;
            let shape = GdnShape { k_heads: g.key_heads, v_heads: g.value_heads, head_dim: g.key_dim };
            let qkvw = shape.qkv_width() as usize;
            let (vh, zw) = (g.value_heads as usize, (g.value_heads * g.value_dim) as usize);
            let row = qkvw + zw;
            // L4 (ASTRAL_Q4_REC_DIRECT=1): in a state-only verify the projections write the record, and the step reads it there (KV-3: a
            // lazy one's too, and its prepared rows).
            let mut prepared = None;
            let (qkvz, abuf, copy_to): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>, _) = match (lz.as_mut().and_then(|z| z.gdn.take()), gdn_rec) {
                (Some((LazyGdn { qkvz, ab, qkv, beta, g }, prev)), _) => {
                    prepared = Some((qkv, beta, g, prev));
                    (qkvz, ab, None)
                }
                (None, Some((q, ab))) if s.rec_direct => (q, ab, None),
                (None, other) => (&mut s.qkvz, &mut s.ab, other),
            };
            // L1 (ASTRAL_Q4_PAR=1): wab on the second lane beside wqkvz.
            let par = s.par.as_ref().filter(|_| t <= 8);
            if let Some(p) = par {
                p.fork(st)?;
                mm(ops, &p.lane, wab, &s.inp, &mut *abuf, t, &s.zero_ids)?;
            }
            match s.mixq_fill.take() {
                Some(f) => ops.gemv.launch_s8_filled(st, wqkvz, nt, &mut *qkvz, f)?,
                None => mm(ops, st, wqkvz, &s.inp, &mut *qkvz, t, &s.zero_ids)?,
            }
            match par {
                Some(p) => p.join(st)?,
                None => mm(ops, st, wab, &s.inp, &mut *abuf, t, &s.zero_ids)?,
            }
            // LQ-PW05: a verify in state-only mode keeps the inputs of this visit's in-place state updates. Copied here, in the
            // GDN phase: under ASTRAL_Q4_SCRATCH_ALIAS=1 the MoE phase reuses this memory.
            if let Some((q, ab)) = copy_to {
                q.copy_range_from_async(0, &*qkvz, 0, t * row, st)?;
                ab.copy_range_from_async(0, &*abuf, 0, t * 2 * vh, st)?;
            }
            let (a, b) = (abuf.view(0, abuf.len())?, abuf.view(vh, abuf.len() - vh)?);
            match (lz.as_ref(), prepared) {
                (Some(z), Some((qkv, beta, gg, prev))) => {
                    let tail = StateOff::of(cst, z.base)?;
                    let kept = if z.gdn_fuse {
                        z.k.gdn_conv_prep(st, shape, &*qkvz, &prev.qkvz, row, &GdnPrep { conv, ab: &*abuf, neg_a, dt_bias }, (&mut *qkv, &mut *beta, &mut *gg), z.tab, tail, nt)?;
                        Some((&prev.qkvz, row, tail))
                    } else {
                        z.k.conv_silu(st, &*qkvz, &prev.qkvz, row, qkv, z.tab, tail, conv, qkvw as u32, nt)?;
                        z.k.conv_state(st, &prev.qkvz, row, z.tab, tail, qkvw as u32, z.segs)?;
                        ops.qw.gdn_prep(st, shape, qkv, &b, &a, 2 * vh, neg_a, dt_bias, beta, gg, nt)?;
                        None
                    };
                    let new = GdnRows { qkv: &*qkv, beta: &*beta, g: &*gg };
                    z.k.gdn_recur(st, &new, &prev.rows(), qkvw, z.tab, StateOff::of(ssm, z.base)?, &mut s.core, g.key_heads, g.value_heads, nt, z.segs, kept)?;
                }
                _ => {
                    ops.qw.conv_silu(st, &*qkvz, row, &mut s.qkvc, nt, cst, conv, qkvw as u32)?;
                    ops.qw.gdn(st, shape, &mut s.qkvc, &b, &a, 2 * vh, neg_a, dt_bias, &mut s.beta, &mut s.g, ssm, &mut s.core, nt, Some(&mut s.gdn_scratch))?;
                }
            }
            let z = qkvz.view(qkvw, qkvz.len() - qkvw)?;
            let gate = match g.output_gate {
                GateKind::Sigmoid => NormGate::Sigmoid,
                GateKind::Silu => NormGate::Silu,
            };
            if s.preq && nt > 8 && ops.gemv.p1_prefill().0 && ops.gemv.s8_per32(out, nt) {
                let core = &s.core;
                return ops.gemv.launch_s8_with(st, out, nt, &mut s.o, |qa| ops.q4.gated_norm_q8(st, core, &z, row, norm, qa, g.value_heads, g.value_dim, eps, gate, nt));
            }
            ops.q4.gated_norm(st, &s.core, &z, row, norm, &mut s.gn, g.value_heads, g.value_dim, eps, gate, nt)?;
            mm(ops, st, out, &s.gn, &mut s.o, t, &s.zero_ids)
        }
        (Mixer::Qsa { wqkvi, wo, q_norm, k_norm, iq_norm, ik_norm }, MixState::Qsa { kv, raw, bkeys }) => {
            let q = &sp.qsa;
            let (heads, kvh, hd) = (q.heads, q.kv_heads, q.head_dim);
            let row = wqkvi.n as usize;
            let off_qk = ((2 * heads + 2 * kvh) * hd) as usize;
            let theta = q.rope_theta as f32;
            let kb = q.block_topk();
            match s.mixq_fill.take() {
                Some(f) => ops.gemv.launch_s8_filled(st, wqkvi, nt, &mut s.qkvi, f)?,
                None => mm(ops, st, wqkvi, &s.inp, &mut s.qkvi, t, &s.zero_ids)?,
            }
            // L1 (ASTRAL_Q4_PAR=1): the attention prep (queries, gate, K / V store) on the second lane beside the indexer.
            let par = s.par.as_ref().filter(|_| t <= 8);
            let pst = match par {
                Some(p) => {
                    p.fork(st)?;
                    &p.lane
                }
                None => st,
            };
            if let Some(z) = lz.as_ref() {
                let QsaKv::Fp8 { kc, vc, ks, vs } = kv else { return Err(bad("a lazy verify without FP8 K / V".into())) };
                let off = Kv8 { kc: StateOff::of(kc, z.base)?, vc: StateOff::of(vc, z.base)?, ks: StateOff::of(ks, z.base)?, vs: StateOff::of(vs, z.base)? };
                let (a, x, keys) = (AttnShape { heads, kv_heads: kvh, rotary: q.rotary_dim, theta, eps, capacity }, idx_shape(sp, capacity), StateOff::of(bkeys, z.base)?);
                z.k.attn_prep8(pst, &s.qkvi, row, q_norm, k_norm, &mut s.q, &mut s.gate, off, z.tab, a, nt)?;
                z.k.idx_prep(st, &s.qkvi, row, off_qk, iq_norm, ik_norm, &mut s.qi, StateOff::of(raw, z.base)?, keys, z.tab, x, nt, z.segs)?;
                z.k.idx_select(st, &s.qi, keys, &mut s.scores, &mut s.kept, &mut s.nkept, z.tab, x, kb, nt, z.segs)?;
                if let Some(p) = par {
                    p.join(st)?;
                }
                z.k.attn_sparse8(st, &s.q, off, &mut s.work, &mut s.attn, &s.kept, &s.nkept, kb, z.tab, a, q.compress, nt, z.attn_fuse.map(|c| (&s.gate, c)))?;
                if z.attn_fuse.is_none() {
                    ops.q4.mul_sigmoid(st, &mut s.attn, &s.gate, t * (heads * hd) as usize)?;
                }
                return mm(ops, st, wo, &s.attn, &mut s.o, t, &s.zero_ids);
            }
            match kv {
                QsaKv::F16 { kc, vc } => ops.qw.attn_prep(pst, &s.qkvi, row, q_norm, k_norm, &mut s.q, &mut s.gate, kc, vc, &s.pos, heads, kvh, q.rotary_dim, theta, eps, capacity, nt)?,
                QsaKv::Fp8 { kc, vc, ks, vs } => {
                    ops.q4.attn_prep8(pst, &s.qkvi, row, q_norm, k_norm, &mut s.q, &mut s.gate, kc, vc, ks, vs, &s.pos, heads, kvh, q.rotary_dim, theta, eps, capacity, nt)?
                }
            }
            ops.q4.idx_prep(st, &s.qkvi, row, off_qk, iq_norm, ik_norm, &mut s.qi, raw, bkeys, &s.pos, q.index_heads, q.index_head_dim, q.compress, q.rotary_dim, theta, eps, capacity, nt)?;
            ops.q4.idx_select(st, &s.qi, &*bkeys, &mut s.scores, &mut s.kept, &mut s.nkept, &s.pos, q.index_heads, q.index_head_dim, q.compress, kb, capacity / q.compress, nt)?;
            if let Some(p) = par {
                p.join(st)?;
            }
            // M4-A2: the reader in launches of at most SPARSE_ROWS rows, so its split workspace is sized for SPARSE_ROWS
            // rows. A row's work reads only its own query, kept blocks, count and position (pos + row), so the outputs
            // are bit for bit those of one launch over all rows.
            let (hq, kbu) = ((heads * hd) as usize, kb as usize);
            for (j, r0) in (0..t).step_by(SPARSE_ROWS).enumerate() {
                let n = (t - r0).min(SPARSE_ROWS);
                let (qv, kept, nkept, pos) = (s.q.view(r0 * hq, n * hq)?, s.kept.view(r0 * kbu, n * kbu)?, s.nkept.view(r0, n)?, s.pos.view(j, 1)?);
                let mut out = s.attn.view_mut(r0 * hq, n * hq)?;
                match kv {
                    QsaKv::F16 { kc, vc } => ops.q4.attn_sparse(st, &qv, &*kc, &*vc, &mut s.work, &mut out, &kept, &nkept, kb, &pos, heads, kvh, q.compress, capacity, n as u32)?,
                    QsaKv::Fp8 { kc, vc, ks, vs } => {
                        ops.q4.attn_sparse8(st, &qv, &*kc, &*vc, &*ks, &*vs, &mut s.work, &mut out, &kept, &nkept, kb, &pos, heads, kvh, q.compress, capacity, n as u32)?
                    }
                }
            }
            if s.preq && nt > 8 && ops.gemv.p1_prefill().0 && ops.gemv.s8_per32(wo, nt) {
                let (attn, gate) = (&s.attn, &s.gate);
                return ops.gemv.launch_s8_with(st, wo, nt, &mut s.o, |qa| ops.q4.mul_sigmoid_q8(st, attn, gate, qa, heads * hd, nt));
            }
            ops.q4.mul_sigmoid(st, &mut s.attn, &s.gate, t * (heads * hd) as usize)?;
            mm(ops, st, wo, &s.attn, &mut s.o, t, &s.zero_ids)
        }
        _ => Err(bad("layer and state kinds differ".into())),
    })?;
    // Q4-21 (ASTRAL_Q4_MIX_Q=1): the MLP step's mix quantises into the P1 MoE's qx where the MoE would quantize(inp) (MOE_NOREP).
    let moe_p1 = nt > 8 && ops.gemv.p1_prefill().1 && (ops.gemv.iq_mma() || (l.moe.gate_up.ty == GemvType::Nvfp4 && l.moe.down.ty == GemvType::Nvfp4));
    s.mixq_want = (fused_mix && moe_p1 && s.p1.as_ref().is_some_and(|q| q.norep && q.qx.k == h)).then_some(MixQ::Qx);
    hc_step(ops, st, sp, &l.mlp_hc, s, nt, TapDst::None, next_attn, |s| {
        let m = &sp.moe;
        let (k, ex, inter, si) = (m.top_k, m.experts, m.inter, m.shared_inter);
        let tk = t * k as usize;
        let sgw = (2 * si + 1) as usize;
        // L1 (ASTRAL_Q4_PAR=1): the shared expert on the second lane beside the router and the routed experts (at most 8 tokens:
        // no P1, no sort, no QX_SHARE and no deferred combine).
        if let Some(p) = s.par.as_ref().filter(|_| t <= 8) {
            p.fork(st)?;
            mm(ops, &p.lane, &l.moe.shared_gu, &s.inp, &mut s.sgu, t, &s.zero_ids)?;
            ops.q4.swiglu(&p.lane, &s.sgu, sgw, si, &mut s.sact, nt)?;
            mm(ops, &p.lane, &l.moe.shared_down, &s.sact, &mut s.sy, t, &s.zero_ids)?;
        }
        // The router stays on the GEMV (P0) under P1, so P1 moves the routing only through its input; Q4-21
        // (ASTRAL_Q4_P1_ROUTER=1) moves a prefill's router onto the tensor cores too.
        // L1 (v3.0.425, ASTRAL_Q4_ROUTER_FUSE=1): at most 8 tokens, the router GEMV, its top-k and (IQ_DQ gate_up) quantize(inp) in
        // one launch, the same bits as the separate kernels below.
        let fuse_router = t <= 8 && s.router_cnt.is_some() && l.moe.router.n == ex && ops.gemv.bf16_warp_rows(&l.moe.router, nt);
        let mut router_qx = false;
        if fuse_router {
            let qx = match s.iq_dq.as_mut() {
                Some((qx, _)) if ops.gemv.iq_dq(&l.moe.gate_up) => Some(qx),
                _ => None,
            };
            router_qx = qx.is_some();
            let cnt = s.router_cnt.as_mut().ok_or_else(|| bad("router counter missing".into()))?;
            ops.q4.router_fused(st, &l.moe.router, &s.inp, &mut s.rl, k, m.norm_topk_prob, &mut s.ids, &mut s.rw, nt, cnt, qx)?;
        } else {
            if s.p1_router && t > 16 {
                mm(ops, st, &l.moe.router, &s.inp, &mut s.rl, t, &s.zero_ids)?;
            } else {
                ops.gemv.launch_ids(st, &l.moe.router, &s.inp, l.moe.router.k, &mut s.rl, &s.zero_ids.view(0, t)?)?;
            }
            ops.q4.router(st, &s.rl, ex, k, m.norm_topk_prob, &mut s.ids, &mut s.rw, nt)?;
        }
        // L0 (ASTRAL_Q4_ROUTE_LOG=1): the routed ids of a launch of at most lmax rows into this visit's slot.
        if t <= s.lmax && s.route_visit < ROUTE_LOG_VISITS {
            let off = s.route_visit * s.lmax * k as usize;
            if let Some(f) = s.route_force.as_ref() {
                s.ids.copy_range_from_async(0, f, off, tk, st)?;
            }
            if let Some(rl) = s.route_log.as_mut() {
                rl.copy_range_from_async(off, &s.ids, 0, tk, st)?;
            }
        }
        let ids = s.ids.view(0, tk)?;
        // Q4-14b / Q4-14c: a launch of more than one token shares each routed expert's weight loads between its slots,
        // up to 8 tokens through the in-kernel grouping and longer launches (prefill) through a sort by expert.
        // Q4-14d (P1, opt-in): the sorted slots of a prefill run on tensor cores with f16 activations instead.
        // Q4-17Q H2a / H2b: IQ experts (GGUF blocks): grouped and sorted kernels keep the per-row GEMV's bits; under P1
        // a prefill takes their tensor-core kernel (step 2) unless ASTRAL_Q4_IQ_MMA=0.
        let nv = l.moe.gate_up.ty == GemvType::Nvfp4 && l.moe.down.ty == GemvType::Nvfp4;
        let p1 = t > 8 && ops.gemv.p1_prefill().1 && (nv || ops.gemv.iq_mma());
        let sorted = t > 8 && ops.gemv.moe_sort();
        let norep = p1 && s.p1.as_ref().is_some_and(|q| q.norep);
        let one = s.norep1 && !p1 && !sorted && t == 1;
        // L1 (ASTRAL_Q4_IQ_DQ=1, B class): at most 8 tokens, IQ3_XXS / IQ3_S experts take int8 activations (dp4a): gate_up reads
        // quantize(inp) (slot s: token s / k, no rep_rows), down reads SwiGLU's int8 output; other types keep the exact path.
        let dq = s.iq_dq.is_some() && !p1 && !sorted && t <= 8;
        let (dq_g, dq_d) = (dq && ops.gemv.iq_dq(&l.moe.gate_up), dq && ops.gemv.iq_dq(&l.moe.down));
        if !norep && !one && !dq_g {
            ops.q4.rep_rows(st, &s.inp, &mut s.xr, h, k, nt)?;
        }
        if p1 {
            let q = s.p1.as_mut().ok_or_else(|| bad("P1 MoE buffers missing".into()))?;
            ops.gemv.sort_slots(st, &ids, ex, &mut s.sort_order, &mut s.sort_start)?;
            // Each launch takes the work list in the item size its kernel expects (Q4-21: 128 slots for the IQ int8 kernels
            // under ASTRAL_Q4_IQ_T128); both lists come from the same sort, so idx is the same.
            let (tg, td) = (ops.gemv.iq_s8_tok(&l.moe.gate_up), ops.gemv.iq_s8_tok(&l.moe.down));
            let mut ni = 0;
            const MMA: u32 = astral_kernels::ops::MMA_TOKENS as u32;
            if tg == MMA || td == MMA {
                ni = ops.gemv.moe_mma_items(st, &s.sort_order, &s.sort_start, tk as u32, ex, &mut q.items, &mut q.idx)?;
            }
            // Q4-21 (ASTRAL_Q4_IQ_T256): or 256 slots; the two matrices then take the same size (both IQ int8 kernels).
            if tg > MMA && td > MMA && tg != td {
                return Err(bad(format!("MoE work items of {tg} and {td} slots in one layer")));
            }
            let wide = if tg > MMA { tg } else { td };
            let mut ni128 = 0;
            if tg > MMA || td > MMA {
                ni128 = ops.gemv.moe_mma_items_tok(st, &s.sort_order, &s.sort_start, tk as u32, ex, &mut q.items128, &mut q.idx, wide)?;
            }
            let (ig, ng) = if tg > MMA { (&q.items128, ni128) } else { (&q.items, ni) };
            let (id, nd) = if td > MMA { (&q.items128, ni128) } else { (&q.items, ni) };
            let xrows = if norep {
                ops.q4.div_u32(st, &q.idx, &mut q.xtok, k, tk as u32)?;
                // Q4-21 (ASTRAL_Q4_MIX_Q=1): hc_step's mix already wrote quantize(inp) into qx.
                if !std::mem::take(&mut s.mixq_qx) {
                    ops.gemv.quantize(st, &s.inp, h, t as u32, &mut q.qx)?;
                }
                t as u32
            } else {
                ops.gemv.quantize(st, &s.xr, h, tk as u32, &mut q.qx)?;
                tk as u32
            };
            let xi = if norep { &q.xtok } else { &q.idx };
            // Q4-21 (ASTRAL_Q4_IQ_SWQ=1): SwiGLU and its quantisation in the gate_up kernel's epilogue (the same bits).
            let fused = q.swq8 && s.iq_swq && ops.gemv.launch_mma_swq(st, &l.moe.gate_up, &q.qx, xrows, &mut q.qa, tk as u32, ig, ng, xi, &q.idx, tk as u32)?;
            if !fused {
                ops.gemv.launch_mma(st, &l.moe.gate_up, &q.qx, xrows, &mut s.gu, tk as u32, ig, ng, xi, &q.idx, tk as u32)?;
            }
            if !fused && q.swq8 {
                ops.qw.swiglu_q8(st, &s.gu, 2 * inter as usize, &mut q.qa, tk as u32)?;
            } else if !fused {
                ops.q4.swiglu(st, &s.gu, 2 * inter as usize, inter, &mut s.act, tk as u32)?;
                ops.gemv.quantize(st, &s.act, inter, tk as u32, &mut q.qa)?;
            }
            // L4 (ASTRAL_Q4_PF_Y16=1): y in f16 where the launch keeps 16-bit streams and the down GEMM takes the t128w kernel.
            s.y16_now = s.y16 && s.xbf && ops.gemv.launch_mma_y16(st, &l.moe.down, &q.qa, tk as u32, &mut s.y.view_as_mut::<u16>()?, tk as u32, id, nd, &q.idx, &q.idx, tk as u32)?;
            if !s.y16_now {
                ops.gemv.launch_mma(st, &l.moe.down, &q.qa, tk as u32, &mut s.y, tk as u32, id, nd, &q.idx, &q.idx, tk as u32)?;
            }
        } else {
            if sorted {
                ops.gemv.sort_slots(st, &ids, ex, &mut s.sort_order, &mut s.sort_start)?;
                ops.gemv.launch_sorted(st, &l.moe.gate_up, &s.xr, h, &mut s.gu, &s.sort_order, &s.sort_start, tk as u32)?;
            } else if dq_g {
                let (qx, _) = s.iq_dq.as_mut().ok_or_else(|| bad("IQ_DQ buffers missing".into()))?;
                if !router_qx {
                    ops.gemv.quantize(st, &s.inp, h, t as u32, qx)?;
                }
                ops.gemv.launch_ids_dq(st, &l.moe.gate_up, qx, k, &mut s.gu, &ids)?;
            } else if t > 1 {
                ops.gemv.launch_ids_grouped(st, &l.moe.gate_up, &s.xr, h, &mut s.gu, &ids)?;
            } else if one {
                ops.gemv.launch_ids(st, &l.moe.gate_up, &s.inp, 0, &mut s.gu, &ids)?;
            } else {
                ops.gemv.launch_ids(st, &l.moe.gate_up, &s.xr, h, &mut s.gu, &ids)?;
            }
            if dq_d {
                let (_, qa) = s.iq_dq.as_mut().ok_or_else(|| bad("IQ_DQ buffers missing".into()))?;
                ops.qw.swiglu_q8(st, &s.gu, 2 * inter as usize, qa, tk as u32)?;
            } else {
                ops.q4.swiglu(st, &s.gu, 2 * inter as usize, inter, &mut s.act, tk as u32)?;
            }
            if sorted {
                ops.gemv.launch_sorted(st, &l.moe.down, &s.act, inter, &mut s.y, &s.sort_order, &s.sort_start, tk as u32)?;
            } else if dq_d {
                let (_, qa) = s.iq_dq.as_ref().ok_or_else(|| bad("IQ_DQ buffers missing".into()))?;
                ops.gemv.launch_ids_dq(st, &l.moe.down, qa, 1, &mut s.y, &ids)?;
            } else if t > 1 {
                ops.gemv.launch_ids_grouped(st, &l.moe.down, &s.act, inter, &mut s.y, &ids)?;
            } else {
                ops.gemv.launch_ids(st, &l.moe.down, &s.act, inter, &mut s.y, &ids)?;
            }
        }
        // Q4-21 (ASTRAL_Q4_QX_SHARE=1): where mm would take the per-32 int8 GEMM (it quantises inp with Gemv::quantize first), the
        // routed experts' activations already hold those int8 rows and scales (norep: quantize(inp), t rows): the same bits.
        let qx_share = s.qx_share && norep && nt > 8 && ops.gemv.p1_prefill().0 && ops.gemv.s8_per32(&l.moe.shared_gu, nt);
        if let Some(p) = s.par.as_ref().filter(|_| t <= 8) {
            p.join(st)?;
        } else {
            if qx_share {
                let q = s.p1.as_ref().ok_or_else(|| bad("P1 MoE buffers missing".into()))?;
                ops.gemv.launch_q8_s8_l(st, &l.moe.shared_gu, &q.qx, nt, &mut s.sgu)?;
            } else {
                mm(ops, st, &l.moe.shared_gu, &s.inp, &mut s.sgu, t, &s.zero_ids)?;
            }
            ops.q4.swiglu(st, &s.sgu, sgw, si, &mut s.sact, nt)?;
            mm(ops, st, &l.moe.shared_down, &s.sact, &mut s.sy, t, &s.zero_ids)?;
        }
        // Q4-21 (ASTRAL_Q4_COMB_INJ=1): hc_step combines (in its lazy inject where that runs, else before injecting).
        if s.comb_inj && nt > 16 {
            s.comb_defer = Some((k, 2 * si as usize, sgw));
            return Ok(());
        }
        let sg = s.sgu.view(2 * si as usize, s.sgu.len() - 2 * si as usize)?;
        if std::mem::take(&mut s.y16_now) {
            return ops.q4.moe_combine(st, &s.y.view_as::<u16>()?, &s.rw, k, &s.sy, &sg, sgw, &mut s.o, h, nt);
        }
        ops.q4.moe_combine(st, &s.y, &s.rw, k, &s.sy, &sg, sgw, &mut s.o, h, nt)
    })
}

#[cfg(test)]
mod tests {
    use super::{bf16_rows_q8_0, row_positions, SPARSE_ROWS};

    fn bf16(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
    }

    #[test]
    fn bf16_rows_q8_0_quantises_each_row_and_appends() {
        let rows: Vec<Vec<f32>> = (0..3).map(|r| (0..64).map(|i| ((i * 7 + r * 13) % 29) as f32 * 0.25 - 3.0).collect()).collect();
        let raw: Vec<u8> = rows.iter().flat_map(|r| bf16(r)).collect();
        let mut got = vec![9u8; 5];
        bf16_rows_q8_0(&raw, 64, &mut got).unwrap();
        assert_eq!(got.len(), 5 + 3 * 2 * 34);
        assert_eq!(&got[..5], &[9u8; 5]);
        for (r, row) in rows.iter().enumerate() {
            let exact: Vec<f32> = bf16(row).as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)).collect();
            let mut want = vec![0u8; 2 * 34];
            astral_quant::quantize_q8_0_into(&exact, &mut want).unwrap();
            assert_eq!(&got[5 + r * 68..5 + (r + 1) * 68], &want[..], "row {r}");
        }
    }

    #[test]
    fn row_positions_start_each_sparse_block() {
        assert_eq!(row_positions(5, 1), vec![5]);
        assert_eq!(row_positions(5, 128), vec![5]);
        assert_eq!(row_positions(5, 129), vec![5, 133]);
        let p = row_positions(1000, 1024);
        assert_eq!(p.len(), 8);
        assert_eq!(p[7], 1000 + 7 * SPARSE_ROWS as i32);
    }

    #[test]
    fn bf16_rows_q8_0_b128_shares_one_scale_per_128() {
        let row: Vec<f32> = (0..256).map(|i| ((i * 37) % 101) as f32 * 0.125 - 6.0).collect();
        let raw = bf16(&row);
        let mut got = Vec::new();
        super::bf16_rows_q8_0_b128(&raw, 256, &mut got).unwrap();
        assert_eq!(got.len(), 8 * 34);
        for g in 0..2 {
            let d0 = &got[g * 136..g * 136 + 2];
            for b in 1..4 {
                assert_eq!(&got[g * 136 + b * 34..g * 136 + b * 34 + 2], d0);
            }
            let amax = row[g * 128..g * 128 + 128].iter().fold(0f32, |a, v| a.max(v.abs()));
            assert!(got[g * 136 + 2..g * 136 + 136].chunks(34).flat_map(|c| c.iter().take(32)).any(|&q| q as i8 == 127 || q as i8 == -127));
            assert!(amax > 0.0);
        }
        assert!(super::bf16_rows_q8_0_b128(&raw, 64, &mut got).is_err());
    }

    #[test]
    fn bf16_rows_q8_0_max_limits_values_and_matches_at_127() {
        let rows: Vec<Vec<f32>> = (0..2).map(|r| (0..96).map(|i| ((i * 11 + r * 5) % 37) as f32 * 0.37 - 6.5).collect()).collect();
        let raw: Vec<u8> = rows.iter().flat_map(|r| bf16(r)).collect();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        bf16_rows_q8_0(&raw, 96, &mut a).unwrap();
        super::bf16_rows_q8_0_max(&raw, 96, 127, &mut b).unwrap();
        assert_eq!(a, b);
        for max in [31u8, 15] {
            let mut got = vec![7u8; 3];
            super::bf16_rows_q8_0_max(&raw, 96, max, &mut got).unwrap();
            assert_eq!(got.len(), 3 + 2 * 3 * 34);
            for blk in got[3..].chunks(34) {
                let q: Vec<i8> = blk[2..].iter().map(|&v| v as i8).collect();
                assert!(q.iter().all(|&v| i32::from(v).abs() <= i32::from(max)), "max {max}");
                assert!(q.iter().any(|&v| i32::from(v).abs() == i32::from(max)), "max {max}");
            }
        }
        assert!(super::bf16_rows_q8_0_max(&raw, 96, 0, &mut b).is_err());
        assert!(super::bf16_rows_q8_0_max(&raw, 96, 128, &mut b).is_err());
    }

    #[test]
    fn bf16_rows_q8_0_rejects_bad_widths() {
        let mut out = Vec::new();
        assert!(bf16_rows_q8_0(&[0u8; 96], 48, &mut out).is_err());
        assert!(bf16_rows_q8_0(&[0u8; 130], 64, &mut out).is_err());
        assert!(bf16_rows_q8_0(&[], 0, &mut out).is_err());
        assert!(out.is_empty());
    }

    struct TempDir(std::path::PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_dir(tag: &str) -> TempDir {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("astral-q4-experts-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir(&p).unwrap();
        TempDir(p)
    }

    fn write_safetensors(dir: &std::path::Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) {
        use std::io::Write;
        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        for (name, dtype, shape, data) in tensors {
            header.insert((*name).into(), serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [off, off + data.len()] }));
            off += data.len();
        }
        let hb = serde_json::to_vec(&header).unwrap();
        let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    fn make_expert_tensors(base: &str, experts: usize, inter: usize, hidden: usize, seed: u64) -> Vec<(String, &'static str, Vec<u64>, Vec<u8>)> {
        let mut s = seed;
        let mut next = || -> u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 33
        };
        let mut out = Vec::with_capacity(experts * 9);
        for e in 0..experts {
            let gu_s2 = 1e-3f32 * (1.0 + (e % 7) as f32 * 0.25);
            let d_s2 = 2e-3f32 * (1.0 + (e % 5) as f32 * 0.5);
            for (proj, n, k, s2) in [("gate_proj", inter, hidden, gu_s2), ("up_proj", inter, hidden, gu_s2), ("down_proj", hidden, inter, d_s2)] {
                let p = format!("{}{base}.{e}.{proj}", super::PREFIX);
                let w: Vec<u8> = (0..n * k / 2).map(|_| next() as u8).collect();
                let sc: Vec<u8> = (0..n * k / 16).map(|_| (next() % 0x7f) as u8).collect();
                out.push((format!("{p}.weight"), "U8", vec![n as u64, (k / 2) as u64], w));
                out.push((format!("{p}.weight_scale"), "F8_E4M3", vec![n as u64, (k / 16) as u64], sc));
                out.push((format!("{p}.weight_scale_2"), "F32", vec![], s2.to_le_bytes().to_vec()));
            }
        }
        out
    }

    fn serial_reference_experts(
        set: &super::SafetensorsSet,
        overlay: Option<&super::SafetensorsSet>,
        overlaid: &std::sync::Mutex<std::collections::BTreeSet<String>>,
        base: &str,
        experts: usize,
        inter: usize,
        hidden: usize,
    ) -> super::Result<super::ExpertPlanes> {
        let read = |name: &str| -> super::Result<Vec<u8>> {
            let full = super::Load::full(name);
            let t = set.tensor(&full).ok_or_else(|| super::bad(format!("missing tensor {full}")))?;
            if let Some(o) = overlay
                && let Some(v) = o.tensor(&full)
            {
                if v.dtype != t.dtype || v.shape != t.shape {
                    return Err(super::bad(format!("overlay {full}: {} {:?} where the checkpoint has {} {:?}", v.dtype, v.shape, t.dtype, t.shape)));
                }
                overlaid.lock().unwrap().insert(full.clone());
                return o.read(&full, 4 << 30);
            }
            set.read(&full, 4 << 30)
        };
        let planes = |name: &str, n: usize, k: usize| -> super::Result<astral_quant::Nvfp4Planes> {
            let w = read(&format!("{name}.weight"))?;
            let s = read(&format!("{name}.weight_scale"))?;
            let s2 = read(&format!("{name}.weight_scale_2"))?;
            let [a, b, c, d] = s2.as_slice() else { return Err(super::bad(format!("{name}.weight_scale_2: {} bytes", s2.len()))) };
            astral_quant::modelopt_nvfp4_to_planes(&w, &s, f32::from_le_bytes([*a, *b, *c, *d]), n, k)
        };
        let (mut gq, mut ga, mut gs) = (Vec::with_capacity(experts * inter * hidden), Vec::new(), Vec::with_capacity(experts));
        let (mut dq, mut da, mut ds) = (Vec::with_capacity(experts * inter * hidden / 2), Vec::new(), Vec::with_capacity(experts));
        for e in 0..experts {
            let b = format!("{base}.{e}");
            let g = planes(&format!("{b}.gate_proj"), inter, hidden)?;
            let u = planes(&format!("{b}.up_proj"), inter, hidden)?;
            let gu = astral_quant::stack_nvfp4_rows(&[&g, &u])?;
            gq.extend_from_slice(&gu.qs);
            ga.extend_from_slice(&gu.aux);
            gs.push(gu.mat_scale);
            let d = planes(&format!("{b}.down_proj"), hidden, inter)?;
            dq.extend_from_slice(&d.qs);
            da.extend_from_slice(&d.aux);
            ds.push(d.mat_scale);
        }
        Ok(super::ExpertPlanes { gq, ga, gs, dq, da, ds })
    }

    #[test]
    fn parallel_experts_match_serial_and_reserve_exact_capacities() {
        let (experts, inter, hidden) = (13usize, 32usize, 64usize);
        let base = "layers.0.mlp.experts";
        let d = temp_dir("parity");
        let owned = make_expert_tensors(base, experts, inter, hidden, 42);
        let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
        write_safetensors(&d.0, &refs);
        let set = super::SafetensorsSet::open(&d.0).unwrap();

        let ref_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let want = serial_reference_experts(&set, None, &ref_ov, base, experts, inter, hidden).unwrap();

        for threads in [1usize, 2, 4] {
            let ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
            let got = super::load_experts_planes(&set, None, &ov, base, experts, inter, hidden, threads).unwrap();
            assert_eq!(got.gq, want.gq, "gq threads={threads}");
            assert_eq!(got.ga, want.ga, "ga threads={threads}");
            assert_eq!(got.gs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.gs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "gs threads={threads}");
            assert_eq!(got.dq, want.dq, "dq threads={threads}");
            assert_eq!(got.da, want.da, "da threads={threads}");
            assert_eq!(got.ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "ds threads={threads}");
            assert_eq!(got.gq.capacity(), experts * inter * hidden);
            assert_eq!(got.ga.capacity(), experts * inter * hidden / 8);
            assert_eq!(got.gs.capacity(), experts);
            assert_eq!(got.dq.capacity(), experts * inter * hidden / 2);
            assert_eq!(got.da.capacity(), experts * inter * hidden / 16);
            assert_eq!(got.ds.capacity(), experts);
            assert!(ov.into_inner().unwrap().is_empty());
        }
    }

    #[test]
    fn parallel_experts_overlay_and_error_cases() {
        let (experts, inter, hidden) = (8usize, 16usize, 32usize);
        let base = "layers.3.mlp.experts";
        let d_base = temp_dir("ov-base");
        let owned = make_expert_tensors(base, experts, inter, hidden, 7);
        let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
        write_safetensors(&d_base.0, &refs);
        let set = super::SafetensorsSet::open(&d_base.0).unwrap();

        // Valid overlay replacing expert 2's gate_proj weight and expert 5's down_proj weight_scale.
        let d_ov = temp_dir("ov-good");
        let ov_gate_name = format!("{}{base}.2.gate_proj.weight", super::PREFIX);
        let ov_down_sc_name = format!("{}{base}.5.down_proj.weight_scale", super::PREFIX);
        let ov_tensors = vec![
            (ov_gate_name.as_str(), "U8", vec![inter as u64, (hidden / 2) as u64], vec![0x5a; inter * hidden / 2]),
            (ov_down_sc_name.as_str(), "F8_E4M3", vec![hidden as u64, (inter / 16) as u64], vec![0x38; hidden * inter / 16]),
        ];
        write_safetensors(&d_ov.0, &ov_tensors);
        let ov_set = super::SafetensorsSet::open(&d_ov.0).unwrap();

        let ref_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let want = serial_reference_experts(&set, Some(&ov_set), &ref_ov, base, experts, inter, hidden).unwrap();
        let par_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let got = super::load_experts_planes(&set, Some(&ov_set), &par_ov, base, experts, inter, hidden, 4).unwrap();
        assert_eq!((got.gq, got.ga, got.dq, got.da), (want.gq, want.ga, want.dq, want.da));
        assert_eq!(par_ov.into_inner().unwrap(), ref_ov.into_inner().unwrap());

        // Mismatched overlay dtype/shape is rejected with the same error message.
        let d_bad_ov = temp_dir("ov-bad");
        write_safetensors(&d_bad_ov.0, &[(ov_gate_name.as_str(), "I8", vec![inter as u64, (hidden / 2) as u64], vec![0; inter * hidden / 2])]);
        let bad_ov_set = super::SafetensorsSet::open(&d_bad_ov.0).unwrap();
        let err = super::load_experts_planes(&set, Some(&bad_ov_set), &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).err().unwrap().to_string();
        assert!(err.contains(&format!("overlay {ov_gate_name}: I8")), "{err}");

        // Mismatched gate_proj / up_proj weight_scale_2 is rejected.
        let d_mismatch = temp_dir("scale-mismatch");
        let mut bad_owned = owned.clone();
        let up_s2_name = format!("{}{base}.4.up_proj.weight_scale_2", super::PREFIX);
        for (n, _, _, b) in &mut bad_owned {
            if n == &up_s2_name {
                *b = 9.5e-2f32.to_le_bytes().to_vec();
            }
        }
        let bad_refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = bad_owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
        write_safetensors(&d_mismatch.0, &bad_refs);
        let mismatch_set = super::SafetensorsSet::open(&d_mismatch.0).unwrap();
        let err = super::load_experts_planes(&mismatch_set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).err().unwrap().to_string();
        assert!(err.contains("stack nvfp4: mat_scale") && err.contains("differ"), "{err}");
    }

    #[test]
    #[ignore]
    fn bench_qwen4_1layer_experts() {
        use std::time::Instant;
        let (experts, inter, hidden) = (256usize, 512usize, 2048usize);
        let base = "layers.0.mlp.experts";
        let d = temp_dir("bench");
        let owned = make_expert_tensors(base, experts, inter, hidden, 12345);
        let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
        write_safetensors(&d.0, &refs);
        drop(refs);
        drop(owned);
        let set = super::SafetensorsSet::open(&d.0).unwrap();

        let median = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        // Warmup + bit-exact check
        let ov0 = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let serial_ref = serial_reference_experts(&set, None, &ov0, base, experts, inter, hidden).unwrap();
        let ov1 = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let par_ref = super::load_experts_planes(&set, None, &ov1, base, experts, inter, hidden, 4).unwrap();
        assert_eq!(par_ref.gq, serial_ref.gq);
        assert_eq!(par_ref.ga, serial_ref.ga);
        assert_eq!(par_ref.gs, serial_ref.gs);
        assert_eq!(par_ref.dq, serial_ref.dq);
        assert_eq!(par_ref.da, serial_ref.da);
        assert_eq!(par_ref.ds, serial_ref.ds);
        drop(serial_ref);
        drop(par_ref);

        let iters = 5;
        let mut serial_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
            let t0 = Instant::now();
            let p = serial_reference_experts(&set, None, &ov, base, experts, inter, hidden).unwrap();
            serial_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(p);
        }

        let mut par1_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
            let t0 = Instant::now();
            let p = super::load_experts_planes(&set, None, &ov, base, experts, inter, hidden, 1).unwrap();
            par1_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(p);
        }

        let mut par4_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
            let t0 = Instant::now();
            let p = super::load_experts_planes(&set, None, &ov, base, experts, inter, hidden, 4).unwrap();
            par4_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(p);
        }

        // Pure CPU repack benchmark (serial old vs 4-thread new modelopt_nvfp4_to_planes_into)
        let proj_q = inter * hidden / 2;
        let proj_a = inter * hidden / 16;
        let raw_w = vec![0x5au8; proj_q];
        let raw_s = vec![0x38u8; proj_a];
        let mut repack_serial_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let (mut gq, mut ga, mut dq, mut da) = (Vec::with_capacity(experts * 2 * proj_q), Vec::new(), Vec::with_capacity(experts * proj_q), Vec::new());
            for _ in 0..experts {
                let g = astral_quant::modelopt_nvfp4_to_planes(&raw_w, &raw_s, 1e-3, inter, hidden).unwrap();
                let u = astral_quant::modelopt_nvfp4_to_planes(&raw_w, &raw_s, 1e-3, inter, hidden).unwrap();
                let gu = astral_quant::stack_nvfp4_rows(&[&g, &u]).unwrap();
                gq.extend_from_slice(&gu.qs);
                ga.extend_from_slice(&gu.aux);
                let d = astral_quant::modelopt_nvfp4_to_planes(&raw_w, &raw_s, 1e-3, hidden, inter).unwrap();
                dq.extend_from_slice(&d.qs);
                da.extend_from_slice(&d.aux);
            }
            repack_serial_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box((gq, ga, dq, da));
        }

        let mut repack_par4_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let mut gq = vec![0u8; experts * 2 * proj_q];
            let mut ga = vec![0u8; experts * 2 * proj_a];
            let mut dq = vec![0u8; experts * proj_q];
            let mut da = vec![0u8; experts * proj_a];
            let chunk = experts.div_ceil(4);
            std::thread::scope(|s| {
                let mut gq_r = gq.as_mut_slice();
                let mut ga_r = ga.as_mut_slice();
                let mut dq_r = dq.as_mut_slice();
                let mut da_r = da.as_mut_slice();
                for e0 in (0..experts).step_by(chunk) {
                    let count = (experts - e0).min(chunk);
                    let (gq_c, r) = gq_r.split_at_mut(count * 2 * proj_q);
                    gq_r = r;
                    let (ga_c, r) = ga_r.split_at_mut(count * 2 * proj_a);
                    ga_r = r;
                    let (dq_c, r) = dq_r.split_at_mut(count * proj_q);
                    dq_r = r;
                    let (da_c, r) = da_r.split_at_mut(count * proj_a);
                    da_r = r;
                    let rw = &raw_w;
                    let rs = &raw_s;
                    s.spawn(move || {
                        for i in 0..count {
                            let (gq0, uq0) = gq_c[i * 2 * proj_q..(i + 1) * 2 * proj_q].split_at_mut(proj_q);
                            let (ga0, ua0) = ga_c[i * 2 * proj_a..(i + 1) * 2 * proj_a].split_at_mut(proj_a);
                            astral_quant::modelopt_nvfp4_to_planes_into(rw, rs, 1e-3, inter, hidden, gq0, ga0).unwrap();
                            astral_quant::modelopt_nvfp4_to_planes_into(rw, rs, 1e-3, inter, hidden, uq0, ua0).unwrap();
                            astral_quant::modelopt_nvfp4_to_planes_into(rw, rs, 1e-3, hidden, inter, &mut dq_c[i * proj_q..(i + 1) * proj_q], &mut da_c[i * proj_a..(i + 1) * proj_a]).unwrap();
                        }
                    });
                }
            });
            repack_par4_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box((gq, ga, dq, da));
        }

        let s_med = median(serial_ms.clone());
        let p1_med = median(par1_ms.clone());
        let p4_med = median(par4_ms.clone());
        let rs_med = median(repack_serial_ms.clone());
        let rp4_med = median(repack_par4_ms.clone());
        eprintln!("=== Qwen4-35B-A3B 1-layer benchmark (256 experts, inter=512, hidden=2048) ===");
        eprintln!("End-to-end serial baseline : {s_med:.1} ms (runs: {serial_ms:.1?})");
        eprintln!("End-to-end new (1 thread)  : {p1_med:.1} ms (runs: {par1_ms:.1?}, speedup: {:.2}x)", s_med / p1_med);
        eprintln!("End-to-end new (4 threads) : {p4_med:.1} ms (runs: {par4_ms:.1?}, speedup: {:.2}x)", s_med / p4_med);
        eprintln!("CPU repack serial baseline : {rs_med:.1} ms (runs: {repack_serial_ms:.1?})");
        eprintln!("CPU repack new (4 threads) : {rp4_med:.1} ms (runs: {repack_par4_ms:.1?}, speedup: {:.2}x)", rs_med / rp4_med);
    }

    #[test]
    fn prefill_run_done_tracks_exact_tokens_across_unaligned_marks() {
        // An unaligned trailing mark splits launches at that mark; done() before each launch must reflect exact completed tokens.
        let tokens = vec![1u32; 10_800];
        let mut run = super::PrefillRun::plan(&tokens, &[8_192, 10_544], 4_096, 3_200).unwrap();
        let mut seen_done = Vec::new();
        let mut seen_marks = Vec::new();
        while !run.is_done() {
            seen_done.push(run.done());
            if let Some(m) = run.advance().unwrap() {
                seen_marks.push(m);
            }
        }
        assert_eq!(seen_done, vec![0, 4_096, 8_192, 10_544]);
        assert_eq!(run.done(), 10_800);
        assert_eq!(seen_marks, vec![8_192, 10_544]);
    }

    #[test]
    fn same_shape_lens_validates_counts_and_lengths() {
        use super::{same_shape_lens, Extent, HostCk, HostPart};

        let make_ck = |lens: &[usize]| HostCk {
            pos: 11,
            resets: 1,
            ple_history: vec![1, 2],
            parts: lens.iter().enumerate().map(|(i, &elems)| HostPart { e: Extent { chunk: 0, off: i * 4096, len: (elems * 4).max(4096) }, elems }).collect(),
        };

        // GDN (conv, ssm) + QSA raw_tail + PLE conv, without draft
        let no_draft = vec![24576, 524288, 384, 73728];
        let ck = make_ck(&no_draft);
        assert!(same_shape_lens(&ck, &no_draft));
        assert!(!same_shape_lens(&ck, &[24576, 524288, 384])); // missing part
        assert!(!same_shape_lens(&ck, &[24576, 524288, 384, 73728, 526336])); // extra part
        assert!(!same_shape_lens(&ck, &[24576, 524288, 256, 73728])); // mismatched QSA raw_tail len

        // With DFlash2 draft ring (kc + vc buffers)
        let with_draft = vec![24576, 524288, 384, 73728, 526336, 526336];
        let ck_draft = make_ck(&with_draft);
        assert!(same_shape_lens(&ck_draft, &with_draft));
        assert!(!same_shape_lens(&ck_draft, &no_draft));
        assert!(!same_shape_lens(&ck_draft, &[24576, 524288, 384, 73728, 526336, 526335]));
    }

    #[test]
    fn a_request_parked_in_its_prefill_takes_no_earlier_checkpoint_along() {
        // A ran to its end (prompt [1, 2, 3]); B starts cold, gives way after 2 tokens and is parked. A's next prompt must not
        // find A's checkpoint on B's state.
        let mut pc = super::PrefixCache::default();
        (pc.hist, pc.ck_prompt, pc.kv) = (Some(vec![1, 2, 3, 4]), vec![1, 2, 3], vec![1, 2, 3, 4]);
        pc.start_over();
        (pc.hist, pc.kv) = (Some(vec![8, 9]), vec![8, 9]);
        let b = pc.take_chain().unwrap();
        assert_eq!(b.hit_with(&[1, 2, 3, 5], true), 0);
        assert_eq!(b.hit_with(&[8, 9, 10], true), 2);
    }

    #[test]
    fn a_host_checkpoint_of_another_run_is_not_the_parked_conversations() {
        use super::{HostCk, HostParked};
        let ck = |pos: u32, resets: u64| HostCk { pos, resets, ple_history: Vec::new(), parts: Vec::new() };
        let parked = |chain: Option<HostCk>| HostParked { ck: ck(20, 7), kv: Vec::new(), bkeys: Vec::new(), chain };
        assert!(parked(Some(ck(11, 7))).has_chain_checkpoint());
        assert!(!parked(Some(ck(11, 6))).has_chain_checkpoint());
        assert!(!parked(None).has_chain_checkpoint());
    }

    #[test]
    fn raw_tail_scatter_ops_round_trips_with_wrap_and_open_zero() {
        use super::raw_tail_scatter_ops;

        let compress = 4usize;
        let idim = 8usize;
        let ring = 6usize;
        let part_off = 4096usize;

        // pos % compress == 0 -> no active tail rows
        assert!(raw_tail_scatter_ops(12, compress, idim, ring, part_off).next().is_none());

        // pos = 11 -> open = 3 rows at positions 8, 9, 10 -> ring slots 2, 3, 4
        let ops: Vec<_> = raw_tail_scatter_ops(11, compress, idim, ring, part_off).collect();
        assert_eq!(ops, vec![(2 * idim, part_off, idim), (3 * idim, part_off + idim * size_of::<f32>(), idim), (4 * idim, part_off + 2 * idim * size_of::<f32>(), idim),]);

        // Simulate park gather -> direct host scatter round-trip with ring wrap-around (pos = 14 -> positions 12, 13 -> ring slots 0, 1)
        let pos = 14u32;
        let open = pos as usize % compress;
        let mut src_ring = vec![0f32; ring * idim];
        for r in 0..ring {
            for c in 0..idim {
                src_ring[r * idim + c] = (r * 100 + c + 1) as f32;
            }
        }
        let mut host_mem = vec![0u8; part_off + (compress - 1) * idim * size_of::<f32>()];
        for j in 0..open {
            let p = pos as usize - open + j;
            let src_slice = &src_ring[(p % ring) * idim..(p % ring) * idim + idim];
            let dst_off = part_off + j * idim * size_of::<f32>();
            for (k, &v) in src_slice.iter().enumerate() {
                host_mem[dst_off + k * 4..dst_off + (k + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let mut dst_ring = vec![-1f32; ring * idim];
        for (dst_off, src_off, elems) in raw_tail_scatter_ops(pos, compress, idim, ring, part_off) {
            for k in 0..elems {
                let bytes: [u8; 4] = host_mem[src_off + k * 4..src_off + (k + 1) * 4].try_into().unwrap();
                dst_ring[dst_off + k] = f32::from_le_bytes(bytes);
            }
        }
        for j in 0..open {
            let slot = (pos as usize - open + j) % ring;
            assert_eq!(&dst_ring[slot * idim..(slot + 1) * idim], &src_ring[slot * idim..(slot + 1) * idim]);
        }
    }

    #[test]
    fn unpark_host_copies_does_not_call_checkpoint_or_load_checkpoint() {
        let src = include_str!("session.rs");
        let start = src.find("fn unpark_host_copies(").expect("unpark_host_copies missing");
        let rest = &src[start..];
        let body_start = rest.find('{').expect("unpark_host_copies body start missing");
        let mut depth = 0usize;
        let mut body_end = None;
        for (idx, ch) in rest[body_start..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        body_end = Some(body_start + idx + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        let body = &rest[body_start..body_end.expect("unpark_host_copies body end missing")];
        assert!(!body.contains(".checkpoint("), "unpark_host_copies must not call Session::checkpoint");
        assert!(!body.contains(".load_checkpoint("), "unpark_host_copies must not call Session::load_checkpoint");
        assert!(!body.contains(".synchronize("), "unpark_host_copies must not run extra stream synchronizations");
    }
}
