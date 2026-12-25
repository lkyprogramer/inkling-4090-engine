// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Q4-13: the RadixArk Qwen4 DFlash2 draft on the GPU, greedy. It runs the semantics of
//! [`super::draft_ref`] (transcribed from SpecForge `9d585d67`) with the checkpoint's BF16 weights,
//! f32 activations and f32 accumulation (the session's launch-invariant GEMV):
//! - context ([`GpuDraft::ingest`]): for each committed token, `ctx = hidden_norm(fc · [taps])`
//!   from the target's taps (the attention inputs [`super::plan::TapStyle::NextAttnInput`] names),
//!   then every layer's `k_norm`-ed, RoPE-d `k_proj` and its `v_proj` of `ctx` into a ring of
//!   `window + block` (or `tmax`) rows;
//! - block ([`GpuDraft::propose`]): `[anchor, mask × (block − 1)]` (the target's raw embedding
//!   rows) at positions `P..P + block` through the layers (pre-norm; attention and MLP each wrapped
//!   in the two-tap grouped dynamic convolution; GQA causal inside the block, each row with its own
//!   sliding window), the final norm, the target LM head on rows `1..block`, top-16 per row and
//!   the candidate selector's greedy walk from the anchor (no softcap).
//!
//! The block's own K/V go to the ring at `P..P + block`; the next [`GpuDraft::ingest`] of the
//! committed tokens overwrites the accepted rows, and the next block rewrites the rest before it
//! reads them. Every call ends synchronised, so the small host uploads at the start of the next one
//! never race a kernel.

use super::draft_ref::DraftSpec;
use super::hostpark::{Extent, HostStore};
use astral_core::{AstralError, Result};
use astral_gpu::{Context, Dev, DevMut, DeviceBuffer, Event, PinnedBuffer, Stream};
use astral_kernels::dspark::{DevIndex, DsparkOps, HeadDst, KvRef, DF2_PARTS, DF2_TOPK, HEAD_DIM};
use astral_kernels::ops::{Gemv, GemvMatrix, GemvType, MultiItem, QAct};
use astral_kernels::qwen4::Qwen4Ops;
use astral_kernels::qwen4_rows::{draft_table, DraftRow, DraftRows, DraftShape, PrepTo, StateOff, DRAFT_WORDS, DRAWN_WORDS, ROWS_MAX};
use astral_kernels::KernelRegistry;
use astral_loader::safetensors_set::SafetensorsSet;
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("qwen4 gpu draft: {m}"))
}

/// `y[t] = m x[t]` for the rows of `ids` (all 0): a six-bit matrix (`ASTRAL_Q4_DRAFT=q6`) of at most ROWS_MAX rows on the tensor cores.
fn gv(gemv: &Gemv, st: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>, ids: &impl Dev<i32>) -> Result<()> {
    if m.q6 && ids.dlen() <= ROWS_MAX {
        return gemv.launch_q6_mma(st, m, x, x_stride, y, ids.dlen() as u32);
    }
    gemv.launch_ids(st, m, x, x_stride, y, ids)
}

/// Q8_0 rows (values, f16 scales of blocks of 32) with values of at most 31: `d = amax / 31` of each block, rounded to nearest.
fn q8_rows_max31(qs: &[u8], sc: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (mut q, mut s) = (Vec::with_capacity(qs.len()), Vec::with_capacity(sc.len()));
    for (b, d) in qs.as_chunks::<32>().0.iter().zip(sc.as_chunks::<2>().0) {
        let amax = b.iter().map(|v| (*v as i8).unsigned_abs()).max().unwrap_or(0);
        let x = 31.0 / f32::from(amax.max(1));
        q.extend(b.iter().map(|v| (f32::from(*v as i8) * x).round() as i8 as u8));
        s.extend_from_slice(&astral_quant::f32_to_f16(astral_quant::f16_to_f32(u16::from_le_bytes(*d)) / x).to_le_bytes());
    }
    (q, s)
}

struct Layer {
    /// `[q | k | v]` rows (block) and `[k | v]` rows (context) of the same weights.
    wqkv: GemvMatrix,
    wkv: GemvMatrix,
    wo: GemvMatrix,
    /// `[gate | up]` rows.
    wgu: GemvMatrix,
    wdown: GemvMatrix,
    aproj: GemvMatrix,
    mproj: GemvMatrix,
    /// Convolution bases `[side][tap][hidden]`.
    abase: DeviceBuffer<f32>,
    mbase: DeviceBuffer<f32>,
    in_ln: DeviceBuffer<f32>,
    post_ln: DeviceBuffer<f32>,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
}

/// The candidates of one proposal: per draft row, the top-16 `(token, logit)` and the selector gate
/// (`[rank]`), for diagnosing a pick against another implementation's.
#[derive(Debug, Clone, Default)]
pub struct ProposalDetail {
    pub cand_ids: Vec<i32>,
    pub cand_logits: Vec<f32>,
    pub gate: Vec<f32>,
    /// Q4-17T: the selector's chance of each pick (`df2_select`).
    pub chance: Vec<f32>,
}

/// The draft's weights, its context ring and the block buffers.
pub struct GpuDraft {
    pub spec: DraftSpec,
    /// Width of one target feature (the target's hidden size).
    pub target_hidden: usize,
    /// Device bytes of the weights.
    pub weight_bytes: u64,
    /// Q4-17d: the matrices' format, "bf16" (as released), "q8" or "q6" (`ASTRAL_Q4_DRAFT=q8`, `q6`: also the LM head rows proposals score).
    pub dense: &'static str,
    /// Device bytes of the ring and the buffers.
    pub state_bytes: u64,
    /// Q4-17f: with the weight arena, (bytes carved, bytes mapped) of the draft's own VMM range (`Session::attach_draft`).
    pub arena: Option<(usize, usize)>,
    /// Rows of the context ring.
    pub ring: u32,
    layers: Vec<Layer>,
    fc: GemvMatrix,
    hidden_norm: DeviceBuffer<f32>,
    norm: DeviceBuffer<f32>,
    sel: GemvMatrix,
    pred: DeviceBuffer<u16>,
    succ: DeviceBuffer<u16>,
    mask_row: Vec<f32>,
    kc: Vec<DeviceBuffer<f32>>,
    vc: Vec<DeviceBuffer<f32>>,
    tmax: usize,
    ctx_raw: DeviceBuffer<f32>,
    ctx_n: DeviceBuffer<f32>,
    kv: DeviceBuffer<f32>,
    xin: DeviceBuffer<f32>,
    res: DeviceBuffer<f32>,
    hn: DeviceBuffer<f32>,
    cin: DeviceBuffer<f32>,
    tmp: DeviceBuffer<f32>,
    cbuf: DeviceBuffer<f32>,
    mlp: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    gu: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    att: DeviceBuffer<f32>,
    /// L1 (v3.0.422, `ASTRAL_Q4_DRAFT_ATTN2=1`): the split attention's partials (one float otherwise).
    att_part: DeviceBuffer<f32>,
    dyn_a: DeviceBuffer<f32>,
    dyn_m: DeviceBuffer<f32>,
    hid: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    part_v: DeviceBuffer<f32>,
    part_i: DeviceBuffer<u32>,
    cand_v: DeviceBuffer<f32>,
    cand_i: DeviceBuffer<i32>,
    gate: DeviceBuffer<f32>,
    chance: DeviceBuffer<f32>,
    /// KV-3: what the selector drew in a proposal through a table of rows ([`DRAWN_WORDS`] per draft).
    drawn: DeviceBuffer<f32>,
    token: DeviceBuffer<i32>,
    /// `[position]` of the rows a call writes (context or block).
    pos: DeviceBuffer<i32>,
    /// Q4-20: whether proposals replay a captured graph (`ASTRAL_Q4_GRAPH=2`), and the graph once captured.
    graph: (bool, Option<astral_gpu::GraphExec>),
    zero_ids: DeviceBuffer<i32>,
    ops: DsparkOps,
    q4: Qwen4Ops,
    /// KV-3 (`ASTRAL_Q4_DRAFT_NB=<n>`, experimental, default the block): proposals run only the block's first n rows (n - 1 drafts).
    nb: usize,
    /// KV-3: proposals for several conversations at once ([`GpuDraft::propose_rows`]).
    rows: Option<RowsMode>,
    /// Q4-17T: `ASTRAL_Q4_DRAFT_FLOOR=f` (0 < f < 1, default off) keeps the drafts while the product of the selector's
    /// chances stays at or above f; the rest are dropped before the verify (a round may then verify the anchor alone).
    floor: Option<f32>,
    /// L1 (v3.0.422, `ASTRAL_Q4_DRAFT_VOCAB`): the LM head rows proposals score, and their token ids ([`GpuDraft::set_vocab`]).
    vocab_sub: Option<(GemvMatrix, DeviceBuffer<i32>)>,
    /// L1 (v3.0.425, `ASTRAL_Q4_DRAFT_S8=1`, Q8_0 draft): the int8 activations of the layers' GEMVs ([`DraftS8`]).
    s8: Option<DraftS8>,
    /// L1 (v3.0.428, `ASTRAL_Q4_DRAFT_TAIL`, experimental): the position of the last complete proposal, whose candidate rows
    /// [`GpuDraft::propose_tail`] may reselect once.
    bank: Option<u32>,
    /// Reusable page-locked host staging buffers for stream-ordered async transfers.
    pin: DraftPin,
}

struct DraftPin {
    xin: PinnedBuffer<f32>,
    pos: PinnedBuffer<i32>,
    token: PinnedBuffer<i32>,
    chance: PinnedBuffer<f32>,
    drawn: PinnedBuffer<f32>,
}

/// KV-3 (`ASTRAL_Q4_LAZY_DRAFT`): the draft is causal (its attention and its convolution read only earlier rows), so the rows of one block
/// can be shared out among conversations without a change to any one's first drafts. The context rows of the tokens kept last are written
/// at the start of the same launch. The kernels find every row's position and ring through a table, so one graph serves all states.
struct RowsMode {
    ops: DraftRows,
    tab: DeviceBuffer<u64>,
    tab_pin: PinnedBuffer<u64>,
    /// Each layer's K and V ring, as offsets in a state.
    kc: Vec<StateOff>,
    vc: Vec<StateOff>,
    lane: Option<FeedLane>,
    /// The graphs of a proposal with its context rows, and of the context rows alone.
    propose: Option<astral_gpu::GraphExec>,
    feed: Option<astral_gpu::GraphExec>,
}

/// `ASTRAL_Q4_DRAFT_PAR=1`: the context rows of a proposal on a stream of their own (a branch of its graph) beside the block's first kernels;
/// each layer's attention waits for that layer's rows. The same kernels into disjoint buffers: the same bits.
struct FeedLane {
    stream: Stream,
    start: Event,
    /// Each layer's rows are in the rings.
    ready: Vec<Event>,
}

impl FeedLane {
    fn new(ctx: &Arc<Context>, layers: usize) -> Result<Self> {
        Ok(Self { stream: Stream::new(ctx)?, start: Event::new_untimed(ctx)?, ready: (0..layers).map(|_| Event::new_untimed(ctx)).collect::<Result<_>>()? })
    }
}

/// KV-3: a conversation's part of a proposal: its state's address, boundary, anchor (and the anchor's embedding row), and rows (the anchor's
/// and one per draft).
pub struct Ask {
    pub base: u64,
    pub pos: u32,
    pub anchor: u32,
    pub row: Vec<f32>,
    pub n: usize,
    pub draw: Draw,
}

/// How a proposal's drafts are drawn: the i-th from the softmax of the selector's scores times `it`, with the uniform `u[i]` (it = 0:
/// the best candidate).
#[derive(Clone, Copy, Default)]
pub struct Draw {
    pub it: f32,
    pub u: [f32; ROWS_MAX],
}

/// A conversation's drafts; the chance that each and those before it are right, by the chance of the best candidate (not of the one drawn:
/// what is cut by it must not depend on the draw); and, when drawn, the distribution each was drawn from.
#[derive(Clone, Default)]
pub struct Guess {
    pub ids: Vec<u32>,
    pub chance: Vec<f32>,
    pub dist: Vec<Vec<(u32, f64)>>,
}

/// The distribution of a draw with `it` over the candidates in `o` (their scores, then the bits of their ids).
fn drawn_from(o: &[f32], it: f32) -> Vec<(u32, f64)> {
    let (sc, id) = o.split_at(o.len() / 2);
    let best = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut q: Vec<(u32, f64)> = id.iter().zip(sc).map(|(i, s)| (i.to_bits(), f64::from((s - best) * it).exp())).collect();
    let all: f64 = q.iter().map(|q| q.1).sum();
    q.iter_mut().for_each(|q| q.1 /= all);
    q
}

/// L1 (v3.0.425, `ASTRAL_Q4_DRAFT_S8=1`): a proposal's layer GEMVs (aproj, wqkv, wo, mproj, wgu, wdown) on the int8 tensor cores
/// ([`Gemv::launch_q_multi_mma`]) instead of the f32-activation shared GEMVs; the kernels before them quantise per 32 (add_rms_q8,
/// df2_conv, swiglu_q8; quant after the attention). Only the drafts change (their int8 rounding): the verify keeps every output.
struct DraftS8 {
    hn: QAct,
    cin: QAct,
    att: QAct,
    act: QAct,
}

fn bf16_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)).collect()
}

impl GpuDraft {
    /// Loads the draft checkpoint in `dir` (`config.json`, `model.safetensors`; every tensor BF16
    /// with the shape the configuration implies, nothing else present) for a target of hidden size
    /// `target_hidden` whose LM head has `lm_rows` rows, launching up to `tmax` tokens at a time.
    /// `own_ring` false (KV-1): the context ring is not allocated; it comes with each conversation's state ([`GpuDraft::exchange`]).
    /// `embed` gives the target's raw embedding row of a token (the mask rows). `reg` holds the kernel modules (the
    /// target's: Q4-17f, one copy on the device).
    pub fn open(ctx: &Arc<Context>, reg: &KernelRegistry, dir: &Path, target_hidden: usize, lm_rows: u32, tmax: usize, own_ring: bool, embed: &dyn Fn(u32) -> Result<Vec<f32>>) -> Result<Self> {
        let v: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?).map_err(|e| bad(format!("config.json: {e}")))?;
        let s = DraftSpec::from_value(&v)?;
        let (h, hd, kvw, qw) = (s.hidden, s.head_dim, s.kv_heads * s.head_dim, s.heads * s.head_dim);
        // What the kernels are written for: 128-wide heads, a two-tap convolution over groups of 16,
        // 16 candidates per row.
        if hd != HEAD_DIM as usize || s.conv_kernel != 2 || s.conv_group != 16 || s.top_k != DF2_TOPK as usize || !h.is_multiple_of(32) || s.block < 2 {
            return Err(bad(format!("unsupported shape: head_dim {hd}, conv {} x group {}, top-k {}, hidden {h}, block {}", s.conv_kernel, s.conv_group, s.top_k, s.block)));
        }
        if s.vocab as u64 > u64::from(lm_rows) || s.vocab.div_ceil(DF2_PARTS as usize) > 4096 {
            return Err(bad(format!("vocabulary {} for a LM head of {lm_rows} rows", s.vocab)));
        }
        // Q4-17d (default bf16): ASTRAL_Q4_DRAFT=q8 loads the draft's matrices in Q8_0, each row quantised from its
        // BF16 values as the trunk's dense Q8_0 (super::session::bf16_rows_q8_0). Norms, convolution bases and the
        // selector codebooks stay as released. The target verifies every proposal, so only the acceptance can change.
        // q6: values of at most 31 packed in six bits, on tensor cores in proposals.
        let (q8, q6) = match astral_core::settings::var("ASTRAL_Q4_DRAFT").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("bf16") => (false, false),
            Ok("q8") => (true, false),
            Ok("q6") => (false, true),
            v => return Err(bad(format!("ASTRAL_Q4_DRAFT={v:?}: want bf16, q8 or q6"))),
        };
        let floor = match astral_core::settings::var("ASTRAL_Q4_DRAFT_FLOOR").as_deref() {
            Err(_) => None,
            Ok(v) => Some(v.parse::<f32>().ok().filter(|f| *f > 0.0 && *f < 1.0).ok_or_else(|| bad(format!("ASTRAL_Q4_DRAFT_FLOOR={v} (0 < f < 1)")))?),
        };
        let set = SafetensorsSet::open(dir)?;
        let taps = s.target_layer_ids.len();
        let expected = 15 * s.layers + 6;
        if set.len() != expected {
            return Err(bad(format!("{} tensors, expected {expected}", set.len())));
        }
        let raw = |name: &str, shape: &[usize]| -> Result<Vec<u8>> {
            let t = set.tensor(name).ok_or_else(|| bad(format!("no tensor {name}")))?;
            if t.dtype != "BF16" || t.shape.iter().map(|&x| x as usize).ne(shape.iter().copied()) {
                return Err(bad(format!("{name}: {} {:?}, expected BF16 {shape:?}", t.dtype, t.shape)));
            }
            set.read(name, 1 << 30)
        };
        let mut weight_bytes = 0u64;
        let mut mat = |names: &[(String, usize)], k: usize| -> Result<GemvMatrix> {
            let mut b = Vec::new();
            let mut n = 0usize;
            for (name, rows) in names {
                b.extend(raw(name, &[*rows, k])?);
                n += rows;
            }
            let m = if q8 {
                let mut blocks = Vec::new();
                super::session::bf16_rows_q8_0(&b, k, &mut blocks)?;
                let (qs, sc) = astral_quant::repack_q8_0(&blocks)?;
                GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &sc, None)?
            } else if q6 {
                let mut blocks = Vec::new();
                super::session::bf16_rows_q8_0_max(&b, k, 31, &mut blocks)?;
                let (qs, sc) = astral_quant::repack_q8_0(&blocks)?;
                GemvMatrix::upload_q6(ctx, n as u32, k as u32, &astral_quant::pack_q6_rows(&qs, n, k)?, &sc)?
            } else {
                GemvMatrix::upload(ctx, GemvType::Bf16, n as u32, k as u32, 1, &b, &[], None)?
            };
            weight_bytes += m.bytes() as u64;
            Ok(m)
        };
        let vecf = |name: &str, shape: &[usize]| -> Result<DeviceBuffer<f32>> { DeviceBuffer::from_slice(ctx, &bf16_f32(&raw(name, shape)?)) };
        let g = 2 * s.conv_kernel * (h / s.conv_group);
        let mut layers = Vec::with_capacity(s.layers);
        for i in 0..s.layers {
            let p = |n: &str| format!("layers.{i}.{n}");
            let (q, k, vv) = (p("self_attn.q_proj.weight"), p("self_attn.k_proj.weight"), p("self_attn.v_proj.weight"));
            layers.push(Layer {
                wqkv: mat(&[(q, qw), (k.clone(), kvw), (vv.clone(), kvw)], h)?,
                wkv: mat(&[(k, kvw), (vv, kvw)], h)?,
                wo: mat(&[(p("self_attn.o_proj.weight"), h)], qw)?,
                wgu: mat(&[(p("mlp.gate_proj.weight"), s.inter), (p("mlp.up_proj.weight"), s.inter)], h)?,
                wdown: mat(&[(p("mlp.down_proj.weight"), h)], s.inter)?,
                aproj: mat(&[(p("attention_conv.kernel_projection.weight"), g)], h)?,
                mproj: mat(&[(p("mlp_conv.kernel_projection.weight"), g)], h)?,
                abase: vecf(&p("attention_conv.base_kernel"), &[2, s.conv_kernel, h])?,
                mbase: vecf(&p("mlp_conv.base_kernel"), &[2, s.conv_kernel, h])?,
                in_ln: vecf(&p("input_layernorm.weight"), &[h])?,
                post_ln: vecf(&p("post_attention_layernorm.weight"), &[h])?,
                q_norm: vecf(&p("self_attn.q_norm.weight"), &[hd])?,
                k_norm: vecf(&p("self_attn.k_norm.weight"), &[hd])?,
            });
        }
        let fc = mat(&[("fc.weight".into(), h)], taps * target_hidden)?;
        let sel = mat(&[("candidate_selector.hidden_projection.weight".into(), s.selector_rank)], h)?;
        let book = |name: &str| -> Result<DeviceBuffer<u16>> {
            let b = raw(name, &[s.vocab, s.selector_rank])?;
            DeviceBuffer::from_slice(ctx, &b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect::<Vec<u16>>())
        };
        let (pred, succ) = (book("candidate_selector.predecessor_codebook")?, book("candidate_selector.successor_codebook")?);
        let hidden_norm = vecf("hidden_norm.weight", &[h])?;
        let norm = vecf("norm.weight", &[h])?;
        weight_bytes += (pred.bytes() + succ.bytes() + hidden_norm.bytes() + norm.bytes()) as u64;
        weight_bytes += layers.iter().map(|l| [&l.abase, &l.mbase, &l.in_ln, &l.post_ln, &l.q_norm, &l.k_norm].iter().map(|b| b.bytes() as u64).sum::<u64>()).sum::<u64>();
        let mask_row = embed(s.mask_token)?;
        if mask_row.len() != h || target_hidden != h {
            return Err(bad(format!("target width {target_hidden} / mask row {} differ from the draft width {h}", mask_row.len())));
        }
        // The ring holds a row's whole window plus the block, and one whole context write.
        let ring = (s.window + s.block).max(tmax);
        let (nb, nd) = (s.block, s.block - 1);
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, n.max(1));
        let parts = nd * (DF2_PARTS * DF2_TOPK) as usize;
        let q4 = Qwen4Ops::new(reg)?;
        let mut me = Self {
            kc: (0..if own_ring { s.layers } else { 0 }).map(|_| z(ring * kvw)).collect::<Result<_>>()?,
            vc: (0..if own_ring { s.layers } else { 0 }).map(|_| z(ring * kvw)).collect::<Result<_>>()?,
            ring: ring as u32,
            tmax,
            ctx_raw: z(tmax * h)?,
            ctx_n: z(tmax * h)?,
            kv: z(tmax * 2 * kvw)?,
            xin: z(nb * h)?,
            res: z(nb * h)?,
            hn: z(nb * h)?,
            cin: z(nb * h)?,
            tmp: z(nb * h)?,
            cbuf: z(nb * h)?,
            mlp: z(nb * h)?,
            act: z(nb * s.inter)?,
            gu: z(nb * 2 * s.inter)?,
            qkv: z(nb * (qw + 2 * kvw))?,
            att: z(nb * qw)?,
            att_part: z(if q4.draft_attn2() { Qwen4Ops::draft_attn_part_len(nb as u32, s.heads as u32) } else { 1 })?,
            dyn_a: z(nb * g)?,
            dyn_m: z(nb * g)?,
            hid: z(nb * h)?,
            logits: z(nd * lm_rows as usize)?,
            part_v: z(parts)?,
            part_i: DeviceBuffer::zeroed(ctx, parts)?,
            cand_v: z(nd * DF2_TOPK as usize)?,
            cand_i: DeviceBuffer::zeroed(ctx, nd * DF2_TOPK as usize)?,
            gate: z(nd * s.selector_rank)?,
            chance: z(nd)?,
            drawn: z(nd * DRAWN_WORDS)?,
            floor,
            graph: (astral_core::settings::var("ASTRAL_Q4_GRAPH").is_ok_and(|v| v == "2"), None),
            token: DeviceBuffer::zeroed(ctx, nb)?,
            pos: DeviceBuffer::zeroed(ctx, 1)?,
            zero_ids: DeviceBuffer::zeroed(ctx, tmax.max(nb))?,
            ops: DsparkOps::new(reg)?,
            q4,
            nb: match astral_core::settings::var("ASTRAL_Q4_DRAFT_NB").ok().filter(|v| !v.is_empty()) {
                None => s.block,
                Some(v) => v.parse().ok().filter(|n| (2..=s.block).contains(n)).ok_or_else(|| bad(format!("ASTRAL_Q4_DRAFT_NB={v} (2..={})", s.block)))?,
            },
            rows: None,
            vocab_sub: None,
            bank: None,
            pin: DraftPin {
                xin: PinnedBuffer::zeroed(ctx, nb * h)?,
                pos: PinnedBuffer::zeroed(ctx, 1)?,
                token: PinnedBuffer::zeroed(ctx, nb)?,
                chance: PinnedBuffer::zeroed(ctx, nd)?,
                drawn: PinnedBuffer::zeroed(ctx, nd * DRAWN_WORDS)?,
            },
            s8: match q8 && astral_core::settings::var("ASTRAL_Q4_DRAFT_S8").is_ok_and(|v| v == "1") {
                true if [h, qw, s.inter].iter().all(|d| d % 128 == 0) => Some(DraftS8 {
                    hn: QAct::new(ctx, h as u32, nb as u32)?,
                    cin: QAct::new(ctx, h as u32, nb as u32)?,
                    att: QAct::new(ctx, qw as u32, nb as u32)?,
                    act: QAct::new(ctx, s.inter as u32, nb as u32)?,
                }),
                true => return Err(bad(format!("ASTRAL_Q4_DRAFT_S8: widths {h} / {qw} / {} must be multiples of 128", s.inter))),
                false => None,
            },
            state_bytes: 0,
            arena: None,
            target_hidden,
            weight_bytes,
            dense: if q6 {
                "q6"
            } else if q8 {
                "q8"
            } else {
                "bf16"
            },
            layers,
            fc,
            hidden_norm,
            norm,
            sel,
            pred,
            succ,
            mask_row,
            spec: s,
        };
        let f = |b: &DeviceBuffer<f32>| b.bytes() as u64;
        me.state_bytes = me.kc.iter().chain(&me.vc).map(f).sum::<u64>()
            + [
                &me.ctx_raw,
                &me.ctx_n,
                &me.kv,
                &me.xin,
                &me.res,
                &me.hn,
                &me.cin,
                &me.tmp,
                &me.cbuf,
                &me.mlp,
                &me.act,
                &me.gu,
                &me.qkv,
                &me.att,
                &me.att_part,
                &me.dyn_a,
                &me.dyn_m,
                &me.hid,
                &me.logits,
                &me.part_v,
                &me.cand_v,
                &me.gate,
                &me.chance,
            ]
            .iter()
            .map(|b| f(b))
            .sum::<u64>()
            + (me.part_i.bytes() + me.cand_i.bytes() + me.token.bytes() + me.pos.bytes() + me.zero_ids.bytes()) as u64;
        Ok(me)
    }

    fn kv_ref(b: &DeviceBuffer<f32>, ring: u32, kvw: u32) -> KvRef {
        KvRef { ptr: b.dptr(), bytes: b.bytes(), rows: ring, stride: kvw, ring: true, half: false }
    }

    /// Appends `rows` committed tokens at positions `pos..` to the context from their taps: row `t`
    /// of `cat` is `[tap 0 | tap 1 | ...]` of token `pos + t`.
    pub fn ingest(&mut self, gemv: &Gemv, st: &Stream, cat: &DeviceBuffer<f32>, rows: usize, pos: u32) -> Result<()> {
        self.ingest_rows(gemv, st, cat, 0, rows, pos)
    }

    /// Q4-21: the rows a proposal at position P reads from the ring lie in P - (window + block) .. P.
    pub fn ctx_rows(&self) -> usize {
        self.spec.window + self.spec.block
    }

    /// Q4-21: [`GpuDraft::ingest`] of rows `first .. first + rows` of `cat`, for tokens at positions `pos..`.
    pub fn ingest_rows(&mut self, gemv: &Gemv, st: &Stream, cat: &DeviceBuffer<f32>, first: usize, rows: usize, pos: u32) -> Result<()> {
        let s = &self.spec;
        let (h, kvh) = (s.hidden, s.kv_heads as u32);
        let kvw = kvh * HEAD_DIM;
        let fk = self.fc.k as usize;
        if rows == 0 || first + rows > self.tmax || cat.len() < (first + rows) * fk {
            return Err(bad(format!("ingest of rows {first}..{} (tmax {}, {} tap values)", first + rows, self.tmax, cat.len())));
        }
        let (eps, theta, ru) = (s.eps as f32, s.rope_theta as f32, rows as u32);
        self.pin.pos.as_mut_slice()[0] = i32::try_from(pos).map_err(|_| bad(format!("position {pos}")))?;
        self.pos.copy_prefix_from_pinned_async(&self.pin.pos, 1, st)?;
        let ids = self.zero_ids.view(0, rows)?;
        gv(gemv, st, &self.fc, &cat.view(first * fk, rows * fk)?, fk as u32, &mut self.ctx_raw.view_mut(0, rows * h)?, &ids)?;
        self.ops.add_rms_q8(st, self.ctx_raw.dptr(), rows * h, None, None, &self.hidden_norm, Some(&mut self.ctx_n), None, ru, h as u32, eps)?;
        let at = DevIndex::of(&self.pos, 0)?;
        for (l, lw) in self.layers.iter().enumerate() {
            gv(gemv, st, &lw.wkv, &self.ctx_n.view(0, rows * h)?, h as u32, &mut self.kv.view_mut(0, rows * 2 * kvw as usize)?, &ids)?;
            let kp = self.kv.dptr();
            self.ops.head_prep(st, kp, 2 * kvw, HeadDst::Cache(Self::kv_ref(&self.kc[l], self.ring, kvw)), Some(&lw.k_norm), true, at, ru, kvh, theta, eps)?;
            self.ops.head_prep(st, kp + 4 * u64::from(kvw), 2 * kvw, HeadDst::Cache(Self::kv_ref(&self.vc[l], self.ring, kvw)), None, false, at, ru, kvh, theta, eps)?;
        }
        st.synchronize()
    }

    /// Q4-20: captures the proposal's kernels (nothing runs) when graphs are on and none is held yet.
    pub fn warm_graph(&mut self, gemv: &Gemv, st: &Stream, lm_head: &GemvMatrix) -> Result<()> {
        if self.graph.0 && self.graph.1.is_none() {
            st.begin_capture()?;
            let body = self.propose_kernels(gemv, st, lm_head, false);
            let end = st.end_capture();
            match body.and(end) {
                Ok(g) => self.graph.1 = Some(g),
                Err(e) => {
                    eprintln!("qwen4 draft: graph capture failed, launching eagerly from now on: {e}");
                    self.graph.0 = false;
                }
            }
        }
        Ok(())
    }

    fn shape(&self) -> DraftShape {
        DraftShape { heads: self.spec.heads as u32, kv_heads: self.spec.kv_heads as u32, window: self.spec.window as u32, ring: self.ring }
    }

    /// The kernels of [`Self::propose`] after its uploads, on `st` (captured by Q4-20).
    fn propose_kernels(&mut self, gemv: &Gemv, st: &Stream, lm_head: &GemvMatrix, rows: bool) -> Result<()> {
        let s = &self.spec;
        // KV-3: positions and rings through the table.
        let rt = self.rows.as_ref().filter(|_| rows);
        let (h, nb) = (s.hidden, self.nb);
        let nd = nb - 1;
        let (hu, nbu) = (h as u32, nb as u32);
        let (heads, kvh) = (s.heads as u32, s.kv_heads as u32);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        let qkvw = qw + 2 * kvw;
        let shape = self.shape();
        let (eps, theta) = (s.eps as f32, s.rope_theta as f32);
        let at = DevIndex::of(&self.pos, 0)?;
        let ids = self.zero_ids.view(0, nb)?;
        let fuse = rt.filter(|r| r.ops.fuse());
        for (l, lw) in self.layers.iter().enumerate() {
            // res = x (+ the previous layer's MLP output); hn = input_norm(res).
            let (xp, add) = if l == 0 { (self.xin.dptr(), None) } else { (self.res.dptr(), Some(&self.cbuf as &dyn Dev<f32>)) };
            match self.s8.as_mut() {
                // L1 (ASTRAL_Q4_DRAFT_S8=1): int8 activations from the norm and the convolution, the GEMVs on int8 tensor cores.
                Some(q) => {
                    self.ops.add_rms_q8(st, xp, nb * h, add, Some(self.res.dptr()), &lw.in_ln, Some(&mut self.hn), Some(&mut q.hn), nbu, hu, eps)?;
                    gemv.launch_q_multi_mma(st, &mut [MultiItem { m: &lw.aproj, x: &q.hn, y: &mut self.dyn_a }], nbu)?;
                    match rt {
                        Some(r) => r.ops.conv(st, &self.hn, &self.dyn_a, &lw.abase, 0, Some(&mut self.cin), Some(&mut q.cin), nbu, hu, &r.tab)?,
                        None => self.ops.df2_conv(st, &self.hn, &self.dyn_a, &lw.abase, 0, Some(&mut self.cin), Some(&mut q.cin), nbu, hu)?,
                    }
                    gemv.launch_q_multi_mma(st, &mut [MultiItem { m: &lw.wqkv, x: &q.cin, y: &mut self.qkv }], nbu)?;
                }
                None => {
                    if l == 0 || fuse.is_none() {
                        self.ops.add_rms_q8(st, xp, nb * h, add, Some(self.res.dptr()), &lw.in_ln, Some(&mut self.hn), None, nbu, hu, eps)?;
                    }
                    gv(gemv, st, &lw.aproj, &self.hn, hu, &mut self.dyn_a, &ids)?;
                    match rt {
                        Some(r) => r.ops.conv(st, &self.hn, &self.dyn_a, &lw.abase, 0, Some(&mut self.cin), None, nbu, hu, &r.tab)?,
                        None => self.ops.df2_conv(st, &self.hn, &self.dyn_a, &lw.abase, 0, Some(&mut self.cin), None, nbu, hu)?,
                    }
                    gv(gemv, st, &lw.wqkv, &self.cin, hu, &mut self.qkv, &ids)?;
                }
            }
            let qp = self.qkv.dptr();
            if let Some(r) = rt {
                if r.ops.fuse() {
                    r.ops.head_prep3(st, qp, qkvw, (r.kc[l], r.vc[l]), (&lw.q_norm, &lw.k_norm), &r.tab, false, nbu, shape, theta, eps)?;
                } else {
                    r.ops.head_prep(st, qp, qkvw, PrepTo::Rows(qp), Some(&lw.q_norm), true, &r.tab, false, nbu, heads, theta, eps)?;
                    r.ops.head_prep(st, qp + 4 * u64::from(qw), qkvw, PrepTo::Ring(r.kc[l], self.ring), Some(&lw.k_norm), true, &r.tab, false, nbu, kvh, theta, eps)?;
                    r.ops.head_prep(st, qp + 4 * u64::from(qw + kvw), qkvw, PrepTo::Ring(r.vc[l], self.ring), None, false, &r.tab, false, nbu, kvh, theta, eps)?;
                }
                if let Some(x) = &r.lane {
                    st.wait_event(&x.ready[l])?;
                }
            } else {
                self.ops.head_prep(st, qp, qkvw, HeadDst::Rows { buf: &mut self.qkv, stride: qkvw }, Some(&lw.q_norm), true, at, nbu, heads, theta, eps)?;
                self.ops.head_prep(st, qp + 4 * u64::from(qw), qkvw, HeadDst::Cache(Self::kv_ref(&self.kc[l], self.ring, kvw)), Some(&lw.k_norm), true, at, nbu, kvh, theta, eps)?;
                self.ops.head_prep(st, qp + 4 * u64::from(qw + kvw), qkvw, HeadDst::Cache(Self::kv_ref(&self.vc[l], self.ring, kvw)), None, false, at, nbu, kvh, theta, eps)?;
            }
            if let Some(r) = rt {
                r.ops.attn(st, &self.qkv, qkvw, r.kc[l], r.vc[l], &mut self.att_part, &mut self.att, &r.tab, nbu, shape)?;
            } else if self.q4.draft_attn2() {
                self.q4.draft_attn_split(st, &self.qkv, qkvw, &self.kc[l], &self.vc[l], &mut self.att_part, &mut self.att, &self.pos, nbu, heads, kvh, s.window as u32, self.ring)?;
            } else {
                self.q4.draft_attn(st, &self.qkv, qkvw, &self.kc[l], &self.vc[l], &mut self.att, &self.pos, nbu, heads, kvh, s.window as u32, self.ring)?;
            }
            match self.s8.as_mut() {
                Some(q) => {
                    self.ops.quant(st, &self.att, qw, nbu, &mut q.att)?;
                    gemv.launch_q_multi_mma(st, &mut [MultiItem { m: &lw.wo, x: &q.att, y: &mut self.tmp }], nbu)?;
                }
                None => gv(gemv, st, &lw.wo, &self.att, qw, &mut self.tmp, &ids)?,
            }
            match rt {
                Some(r) if r.ops.fuse() => r.ops.conv_rms(st, &self.tmp, &self.dyn_a, &lw.abase, &mut self.res, &lw.post_ln, &mut self.hn, nbu, hu, &r.tab, eps)?,
                Some(r) => r.ops.conv(st, &self.tmp, &self.dyn_a, &lw.abase, 1, Some(&mut self.cbuf), None, nbu, hu, &r.tab)?,
                None => self.ops.df2_conv(st, &self.tmp, &self.dyn_a, &lw.abase, 1, Some(&mut self.cbuf), None, nbu, hu)?,
            }
            // res += attention side; hn = post_norm(res).
            match self.s8.as_mut() {
                Some(q) => {
                    self.ops.add_rms_q8(st, self.res.dptr(), nb * h, Some(&self.cbuf), Some(self.res.dptr()), &lw.post_ln, Some(&mut self.hn), Some(&mut q.hn), nbu, hu, eps)?;
                    gemv.launch_q_multi_mma(st, &mut [MultiItem { m: &lw.mproj, x: &q.hn, y: &mut self.dyn_m }], nbu)?;
                    match rt {
                        Some(r) => r.ops.conv(st, &self.hn, &self.dyn_m, &lw.mbase, 0, Some(&mut self.cin), Some(&mut q.cin), nbu, hu, &r.tab)?,
                        None => self.ops.df2_conv(st, &self.hn, &self.dyn_m, &lw.mbase, 0, Some(&mut self.cin), Some(&mut q.cin), nbu, hu)?,
                    }
                    gemv.launch_q_multi_mma(st, &mut [MultiItem { m: &lw.wgu, x: &q.cin, y: &mut self.gu }], nbu)?;
                    self.ops.swiglu_q8(st, &self.gu, nbu, &mut q.act)?;
                    gemv.launch_q_multi_mma(st, &mut [MultiItem { m: &lw.wdown, x: &q.act, y: &mut self.mlp }], nbu)?;
                }
                None => {
                    if fuse.is_none() {
                        self.ops.add_rms_q8(st, self.res.dptr(), nb * h, Some(&self.cbuf), Some(self.res.dptr()), &lw.post_ln, Some(&mut self.hn), None, nbu, hu, eps)?;
                    }
                    gv(gemv, st, &lw.mproj, &self.hn, hu, &mut self.dyn_m, &ids)?;
                    match rt {
                        Some(r) => r.ops.conv(st, &self.hn, &self.dyn_m, &lw.mbase, 0, Some(&mut self.cin), None, nbu, hu, &r.tab)?,
                        None => self.ops.df2_conv(st, &self.hn, &self.dyn_m, &lw.mbase, 0, Some(&mut self.cin), None, nbu, hu)?,
                    }
                    gv(gemv, st, &lw.wgu, &self.cin, hu, &mut self.gu, &ids)?;
                    self.q4.swiglu(st, &self.gu, 2 * s.inter, s.inter as u32, &mut self.act, nbu)?;
                    gv(gemv, st, &lw.wdown, &self.act, s.inter as u32, &mut self.mlp, &ids)?;
                }
            }
            match rt {
                Some(r) if r.ops.fuse() => {
                    let (w, y) = self.layers.get(l + 1).map_or((&self.norm, &mut self.hid), |n| (&n.in_ln, &mut self.hn));
                    r.ops.conv_rms(st, &self.mlp, &self.dyn_m, &lw.mbase, &mut self.res, w, y, nbu, hu, &r.tab, eps)?
                }
                Some(r) => r.ops.conv(st, &self.mlp, &self.dyn_m, &lw.mbase, 1, Some(&mut self.cbuf), None, nbu, hu, &r.tab)?,
                None => self.ops.df2_conv(st, &self.mlp, &self.dyn_m, &lw.mbase, 1, Some(&mut self.cbuf), None, nbu, hu)?,
            }
        }
        if fuse.is_none() {
            self.ops.add_rms_q8(st, self.res.dptr(), nb * h, Some(&self.cbuf), Some(self.res.dptr()), &self.norm, Some(&mut self.hid), None, nbu, hu, eps)?;
        }
        // Rows 1..block: the target LM head, top-16, the selector's gate and its walk.
        let rows = self.hid.view(h, nd * h)?;
        let ids = self.zero_ids.view(0, nd)?;
        // L1 (v3.0.422, ASTRAL_Q4_DRAFT_VOCAB): only the subset's rows, the candidates mapped back to token ids.
        let (lm, nv) = match &self.vocab_sub {
            Some((m, _)) => (m, m.n),
            None => (lm_head, s.vocab as u32),
        };
        gv(gemv, st, lm, &rows, hu, &mut self.logits, &ids)?;
        match fuse.filter(|_| nv <= DraftRows::TOPK_MAX) {
            Some(r) => r.ops.topk(st, &self.logits, lm.n, nv, nd as u32, (&mut self.part_v, &mut self.part_i), (&mut self.cand_v, &mut self.cand_i))?,
            None => self.ops.df2_topk(st, &self.logits, lm.n, nv, nd as u32, &mut self.part_v, &mut self.part_i, &mut self.cand_v, &mut self.cand_i)?,
        }
        if let Some((_, map)) = &self.vocab_sub {
            self.q4.draft_remap(st, &mut self.cand_i, map, nd as u32 * DF2_TOPK)?;
        }
        gv(gemv, st, &self.sel, &rows, hu, &mut self.gate, &ids)?;
        match rt {
            Some(r) => {
                r.ops.select(st, (&self.cand_i, &self.cand_v), &self.gate, (&self.pred, &self.succ), s.selector_rank as u32, s.vocab as u32, &mut self.token, nd as u32, &mut self.drawn, &r.tab)
            }
            None => {
                self.ops.df2_select(st, &self.cand_i, &self.cand_v, &self.gate, &self.pred, &self.succ, s.selector_rank as u32, s.vocab as u32, &self.token, nd as u32, 0.0, &mut self.chance, None)
            }
        }
    }

    /// KV-3: from here proposals go through [`GpuDraft::propose_rows`]; the rings held are those of the state at `base`. False when the
    /// draft's settings do not allow it.
    pub fn enable_rows(&mut self, ctx: &Arc<Context>, reg: &KernelRegistry, base: u64) -> Result<bool> {
        if !self.q4.draft_attn2() || self.nb != ROWS_MAX || self.kc.len() != self.spec.layers || self.tmax < ROWS_MAX {
            return Ok(false);
        }
        let off = |v: &[DeviceBuffer<f32>]| v.iter().map(|b| StateOff::of(b, base)).collect::<Result<Vec<_>>>();
        let (kc, vc) = (off(&self.kc)?, off(&self.vc)?);
        let mut ops = DraftRows::new(reg)?;
        match astral_core::settings::var("ASTRAL_Q4_DRAFT_ATTN_TC").as_deref() {
            Err(_) | Ok("0") => {}
            Ok("1") => {
                ops.set_tc(true);
                self.att_part = DeviceBuffer::zeroed(ctx, ops.part_len(ROWS_MAX as u32, self.shape()))?;
            }
            Ok(v) => return Err(bad(format!("ASTRAL_Q4_DRAFT_ATTN_TC={v} (0 or 1)"))),
        }
        let lane = match astral_core::settings::var("ASTRAL_Q4_DRAFT_PAR").as_deref() {
            Err(_) | Ok("0") => None,
            Ok("1") => Some(FeedLane::new(ctx, self.spec.layers)?),
            Ok(v) => return Err(bad(format!("ASTRAL_Q4_DRAFT_PAR={v} (0 or 1)"))),
        };
        match astral_core::settings::var("ASTRAL_Q4_DRAFT_FUSE").as_deref() {
            Err(_) | Ok("0") => {}
            Ok("1") if self.s8.is_none() => ops.set_fuse(true),
            Ok(v) => return Err(bad(format!("ASTRAL_Q4_DRAFT_FUSE={v} (0 or 1, without ASTRAL_Q4_DRAFT_S8)"))),
        }
        self.rows = Some(RowsMode { ops, lane, tab: DeviceBuffer::zeroed(ctx, DRAFT_WORDS)?, tab_pin: PinnedBuffer::zeroed(ctx, DRAFT_WORDS)?, kc, vc, propose: None, feed: None });
        Ok(true)
    }

    /// The context rows of the first ROWS_MAX rows of `cat` into the rings the table names ([`Self::ingest_rows`]). A row past the kept ones
    /// is skipped.
    fn feed_kernels(&mut self, gemv: &Gemv, st: &Stream, cat: &DeviceBuffer<f32>) -> Result<()> {
        let s = &self.spec;
        let (h, kvh, n) = (s.hidden, s.kv_heads as u32, ROWS_MAX);
        let (kvw, fk, nu) = (kvh * HEAD_DIM, self.fc.k as usize, n as u32);
        let (eps, theta) = (s.eps as f32, s.rope_theta as f32);
        let r = self.rows.as_ref().ok_or_else(|| bad("proposals of several conversations are off".into()))?;
        let ids = self.zero_ids.view(0, n)?;
        let lane = r.lane.as_ref();
        if let Some(x) = lane {
            x.start.record(st)?;
            x.stream.wait_event(&x.start)?;
        }
        let st = lane.map_or(st, |x| &x.stream);
        gv(gemv, st, &self.fc, &cat.view(0, n * fk)?, fk as u32, &mut self.ctx_raw.view_mut(0, n * h)?, &ids)?;
        self.ops.add_rms_q8(st, self.ctx_raw.dptr(), n * h, None, None, &self.hidden_norm, Some(&mut self.ctx_n), None, nu, h as u32, eps)?;
        for (l, lw) in self.layers.iter().enumerate() {
            gv(gemv, st, &lw.wkv, &self.ctx_n.view(0, n * h)?, h as u32, &mut self.kv.view_mut(0, n * 2 * kvw as usize)?, &ids)?;
            let kp = self.kv.dptr();
            if r.ops.fuse() {
                r.ops.head_prep3(st, kp, 2 * kvw, (r.kc[l], r.vc[l]), (&lw.q_norm, &lw.k_norm), &r.tab, true, nu, self.shape(), theta, eps)?;
            } else {
                r.ops.head_prep(st, kp, 2 * kvw, PrepTo::Ring(r.kc[l], self.ring), Some(&lw.k_norm), true, &r.tab, true, nu, kvh, theta, eps)?;
                r.ops.head_prep(st, kp + 4 * u64::from(kvw), 2 * kvw, PrepTo::Ring(r.vc[l], self.ring), None, false, &r.tab, true, nu, kvh, theta, eps)?;
            }
            if let Some(x) = lane {
                x.ready[l].record(st)?;
            }
        }
        Ok(())
    }

    /// The context rows alone: `st` waits for all of them.
    fn feed_alone(&mut self, gemv: &Gemv, st: &Stream, cat: &DeviceBuffer<f32>) -> Result<()> {
        self.feed_kernels(gemv, st, cat)?;
        self.rows.iter().flat_map(|r| &r.lane).flat_map(|x| &x.ready).try_for_each(|e| st.wait_event(e))
    }

    /// KV-3: captures the graphs of [`GpuDraft::propose_rows`] and [`GpuDraft::feed_rows`] when graphs are on.
    pub fn warm_rows(&mut self, gemv: &Gemv, st: &Stream, lm_head: &GemvMatrix, cat: &DeviceBuffer<f32>) -> Result<()> {
        if !self.graph.0 || self.rows.as_ref().is_none_or(|r| r.propose.is_some()) {
            return Ok(());
        }
        st.begin_capture()?;
        let body = self.feed_alone(gemv, st, cat);
        let feed = st.end_capture();
        body?;
        st.begin_capture()?;
        let body = self.feed_kernels(gemv, st, cat).and_then(|()| self.propose_kernels(gemv, st, lm_head, true));
        let propose = st.end_capture();
        body?;
        if let Some(r) = self.rows.as_mut() {
            (r.feed, r.propose) = (Some(feed?), Some(propose?));
        }
        Ok(())
    }

    /// KV-3: only the context rows `feed` (row i of it: row i of `cat`).
    pub fn feed_rows(&mut self, gemv: &Gemv, st: &Stream, cat: &DeviceBuffer<f32>, feed: &[DraftRow]) -> Result<()> {
        let r = self.rows.as_mut().ok_or_else(|| bad("proposals of several conversations are off".into()))?;
        let tab = draft_table(&[], feed, &[])?;
        r.tab_pin.as_mut_slice()[..tab.len()].copy_from_slice(&tab);
        r.tab.copy_prefix_from_pinned_async(&r.tab_pin, tab.len(), st)?;
        match &r.feed {
            Some(g) => g.launch(st)?,
            None => self.feed_alone(gemv, st, cat)?,
        }
        st.synchronize()
    }

    /// KV-3: [`GpuDraft::propose`] for several conversations in one block of rows (at most ROWS_MAX in all), after the context rows `feed`. For
    /// each its drafts (one fewer than its rows, cut at the floor).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_rows(&mut self, gemv: &Gemv, st: &Stream, lm_head: &GemvMatrix, cat: &DeviceBuffer<f32>, asks: &[Ask], feed: &[DraftRow]) -> Result<Vec<Guess>> {
        let h = self.spec.hidden;
        let all: usize = asks.iter().map(|a| a.n).sum();
        if asks.is_empty() || all > ROWS_MAX || asks.iter().any(|a| a.n == 0 || a.row.len() != h || a.base == 0) || lm_head.k as usize != h {
            return Err(bad(format!("a proposal of {all} rows for {} conversations", asks.len())));
        }
        self.bank = None;
        let mut block = Vec::with_capacity(ROWS_MAX);
        let mut draws = Vec::with_capacity(ROWS_MAX);
        let (xp, tp) = (self.pin.xin.as_mut_slice(), self.pin.token.as_mut_slice());
        let mut row_idx = 0usize;
        for (i, a) in asks.iter().enumerate() {
            let first = block.len() as u32;
            // The last one's rows fill the block: every row needs a state.
            let n = if i + 1 == asks.len() { ROWS_MAX - block.len() } else { a.n };
            tp[row_idx] = i32::try_from(a.anchor).map_err(|_| bad(format!("anchor {}", a.anchor)))?;
            xp[row_idx * h..(row_idx + 1) * h].copy_from_slice(&a.row);
            row_idx += 1;
            for _ in 1..n {
                xp[row_idx * h..(row_idx + 1) * h].copy_from_slice(&self.mask_row);
                tp[row_idx] = 0;
                row_idx += 1;
            }
            draws.extend((0..n).map(|r| (if r == 0 { 0.0 } else { a.draw.u[r - 1] }, a.draw.it)));
            block.extend((0..n as u32).map(|r| DraftRow { base: a.base, pos: a.pos + r, first }));
        }
        self.xin.copy_prefix_from_pinned_async(&self.pin.xin, ROWS_MAX * h, st)?;
        self.token.copy_prefix_from_pinned_async(&self.pin.token, ROWS_MAX, st)?;
        let tab = draft_table(&block, feed, &draws)?;
        let r = self.rows.as_mut().ok_or_else(|| bad("proposals of several conversations are off".into()))?;
        r.tab_pin.as_mut_slice()[..tab.len()].copy_from_slice(&tab);
        r.tab.copy_prefix_from_pinned_async(&r.tab_pin, tab.len(), st)?;
        match &r.propose {
            Some(g) => g.launch(st)?,
            None => {
                self.feed_kernels(gemv, st, cat)?;
                self.propose_kernels(gemv, st, lm_head, true)?;
            }
        }
        self.drawn.copy_to_pinned_async(&mut self.pin.drawn, 0, st)?;
        st.synchronize()?;
        let drawn = self.pin.drawn.as_slice();
        let mut at = 0;
        Ok(asks
            .iter()
            .map(|a| {
                let (mut p, mut out) = (1f32, Guess::default());
                for o in drawn.as_chunks::<DRAWN_WORDS>().0.iter().skip(at).take(a.n - 1) {
                    p *= o[1];
                    if self.floor.is_some_and(|f| p < f) {
                        break;
                    }
                    out.ids.push(o[0].to_bits());
                    out.chance.push(p);
                    if a.draw.it > 0.0 {
                        out.dist.push(drawn_from(&o[2..], a.draw.it));
                    }
                }
                at += a.n;
                out
            })
            .collect())
    }

    /// L1 (v3.0.422, `ASTRAL_Q4_DRAFT_VOCAB`): proposals score only the LM head rows of `ids` (token ids in any order, repeats
    /// dropped; a copy of those rows) and map their candidates back to token ids. Only the drafts change (the verify keeps
    /// the output). Drops a captured proposal graph.
    pub fn set_vocab(&mut self, ctx: &Arc<Context>, lm_head: &GemvMatrix, ids: &[u32]) -> Result<()> {
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let vocab = self.spec.vocab.min(lm_head.n as usize);
        if ids.len() < DF2_TOPK as usize
            || ids.last().is_some_and(|&t| t as usize >= vocab)
            || lm_head.n_mats != 1
            || lm_head.ty.iq_block_bytes().is_some()
            || lm_head.frag.is_some()
            || lm_head.mx_scale.is_some()
        {
            return Err(bad(format!("draft vocabulary of {} ids (largest {:?}) for a {:?} LM head of {} rows", ids.len(), ids.last(), lm_head.ty, lm_head.n)));
        }
        // L1 (v3.0.428): a split head (ASTRAL_Q4_HEAD=hybrid) holds exactly these rows in Q8_0; the draft takes a copy of them.
        if let Some(sp) = &lm_head.split {
            if sp.rows != ids {
                return Err(bad(format!("draft vocabulary of {} ids is not the split head's {} Q8_0 rows", ids.len(), sp.rows.len())));
            }
            let (qs, sc) = (sp.q8.qs.to_vec()?, sp.q8.aux.to_vec()?);
            if self.dense == "q6" {
                let (q, s) = q8_rows_max31(&qs, &sc);
                let m = GemvMatrix::upload_q6(ctx, sp.q8.n, sp.q8.k, &astral_quant::pack_q6_rows(&q, sp.q8.n as usize, sp.q8.k as usize)?, &s)?;
                return self.set_vocab_rows(ctx, m, &ids);
            }
            let mut m = GemvMatrix::upload(ctx, GemvType::Q8_0, sp.q8.n, sp.q8.k, 1, &qs, &sc, None)?;
            m.b128 = sp.q8.b128;
            return self.set_vocab_rows(ctx, m, &ids);
        }
        let (rq, ra) = lm_head.ty.row_bytes(lm_head.k);
        // L1 (v3.0.427): a tensor-core NVFP4 head (ASTRAL_Q4_HEAD=nvfp4) gives its rows back from the tiles, and the subset
        // is tiled again with the same matrix factor.
        let (qs, aux, head_scale) = match lm_head.tc_head {
            true => {
                let (q, a, s) = lm_head.head_tc_planes()?;
                (q, a, Some(s))
            }
            false => (lm_head.qs.to_vec()?, lm_head.aux.to_vec()?, None),
        };
        let (mut sq, mut sa) = (Vec::with_capacity(ids.len() * rq), Vec::with_capacity(ids.len() * ra));
        for &t in &ids {
            let t = t as usize;
            sq.extend_from_slice(&qs[t * rq..(t + 1) * rq]);
            sa.extend_from_slice(&aux[t * ra..(t + 1) * ra]);
        }
        let mut m = match head_scale {
            Some(s) => GemvMatrix::upload_head_tc(ctx, ids.len() as u32, lm_head.k, &sq, &sa, s)?,
            None => GemvMatrix::upload(ctx, lm_head.ty, ids.len() as u32, lm_head.k, 1, &sq, &sa, None)?,
        };
        m.b128 = lm_head.b128;
        self.set_vocab_rows(ctx, m, &ids)
    }

    /// L1 (v3.0.428, `ASTRAL_Q4_HEAD_DRAFT=q8`): [`GpuDraft::set_vocab`] with the rows already gathered: `m` holds the LM head
    /// rows of `ids` (strictly increasing token ids) in that order.
    pub fn set_vocab_rows(&mut self, ctx: &Arc<Context>, m: GemvMatrix, ids: &[u32]) -> Result<()> {
        self.bank = None;
        if ids.len() < DF2_TOPK as usize || m.n as usize != ids.len() || m.n_mats != 1 || !ids.windows(2).all(|w| w[0] < w[1]) || ids.last().is_some_and(|&t| t as usize >= self.spec.vocab) {
            return Err(bad(format!("draft vocabulary rows: {} rows for {} ids (largest {:?})", m.n, ids.len(), ids.last())));
        }
        let map: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        self.weight_bytes += (m.bytes() + 4 * map.len()) as u64;
        self.vocab_sub = Some((m, DeviceBuffer::from_slice(ctx, &map)?));
        self.graph.1 = None;
        Ok(())
    }

    /// L1 (v3.0.422): the LM head rows proposals score under [`GpuDraft::set_vocab`] (None: all).
    pub fn vocab_rows(&self) -> Option<u32> {
        self.vocab_sub.as_ref().map(|(m, _)| m.n)
    }

    /// The `block - 1` draft tokens after `anchor` (raw target embedding row `anchor_row`) for the
    /// block at positions `pos..pos + block`; the context must hold positions `..pos`. With
    /// `detail`, also the candidates and the selector gate of every draft row.
    #[allow(clippy::too_many_arguments)]
    pub fn propose(&mut self, gemv: &Gemv, st: &Stream, lm_head: &GemvMatrix, anchor_row: &[f32], anchor: u32, pos: u32, detail: Option<&mut ProposalDetail>) -> Result<Vec<u32>> {
        let s = &self.spec;
        let (h, nb) = (s.hidden, self.nb);
        if anchor_row.len() != h || lm_head.k as usize != h {
            return Err(bad(format!("anchor row of {} / LM head of width {} for hidden {h}", anchor_row.len(), lm_head.k)));
        }
        self.bank = None;
        // Host uploads: the stream is idle (every call ends synchronised).
        let xp = self.pin.xin.as_mut_slice();
        xp[..h].copy_from_slice(anchor_row);
        for i in 1..nb {
            xp[i * h..(i + 1) * h].copy_from_slice(&self.mask_row);
        }
        self.xin.copy_prefix_from_pinned_async(&self.pin.xin, nb * h, st)?;
        self.pin.pos.as_mut_slice()[0] = i32::try_from(pos).map_err(|_| bad(format!("position {pos}")))?;
        self.pos.copy_prefix_from_pinned_async(&self.pin.pos, 1, st)?;
        let tp = self.pin.token.as_mut_slice();
        tp[0] = i32::try_from(anchor).map_err(|_| bad(format!("anchor {anchor}")))?;
        tp[1..nb].fill(0);
        self.token.copy_prefix_from_pinned_async(&self.pin.token, nb, st)?;
        // Q4-20: with ASTRAL_Q4_GRAPH=2 the kernels below replay a graph captured once (the inputs above live in fixed
        // device buffers and every launch's shape is the block's).
        self.warm_graph(gemv, st, lm_head)?;
        match self.graph.1.as_ref().filter(|_| self.graph.0) {
            Some(g) => g.launch(st)?,
            None => self.propose_kernels(gemv, st, lm_head, false)?,
        }
        self.token.copy_range_to_pinned_async(1, nb - 1, &mut self.pin.token, 0, st)?;
        if self.floor.is_some() {
            self.chance.copy_range_to_pinned_async(0, nb - 1, &mut self.pin.chance, 0, st)?;
        }
        st.synchronize()?;
        self.bank = Some(pos);
        if let Some(d) = detail {
            d.cand_ids = self.cand_i.to_vec()?;
            d.cand_logits = self.cand_v.to_vec()?;
            d.gate = self.gate.to_vec()?;
            d.chance = self.chance.to_vec()?;
        }
        let mut drafts: Vec<u32> = self.pin.token.as_slice()[..nb - 1].iter().map(|&t| t as u32).collect();
        self.cut_floor_pinned(&mut drafts);
        Ok(drafts)
    }

    /// KV-3: the product of the selector's chances up to each of the last proposal's first `n` drafts.
    pub fn chances(&self, n: usize) -> Result<Vec<f32>> {
        let mut p = 1f32;
        Ok(self
            .chance
            .to_vec_range(0, n)?
            .iter()
            .map(|c| {
                p *= c;
                p
            })
            .collect())
    }

    /// Q4-17T: drops the drafts after the product of the selector's chances falls below the floor (when one is set),
    /// reading chances already copied asynchronously into `self.pin.chance`.
    fn cut_floor_pinned(&self, drafts: &mut Vec<u32>) {
        if let Some(f) = self.floor {
            let chance = self.pin.chance.as_slice();
            let (mut p, mut k) = (1f32, 0usize);
            while k < drafts.len().min(chance.len()) {
                p *= chance[k];
                if p < f {
                    break;
                }
                k += 1;
            }
            drafts.truncate(k);
        }
    }

    /// L1 (v3.0.428, `ASTRAL_Q4_DRAFT_TAIL`, experimental): after a commit moved the boundary to `pos` with the target's
    /// `anchor`, the last proposal's candidate rows that predict `pos + 1..` (from row `pos - P` on, P that proposal's
    /// position; a commit does not touch the candidates or the gates) through the same selector with `anchor` as their
    /// first predecessor, the floor from a product of 1. Each proposal once; None when there is none or no row is left.
    pub fn propose_tail(&mut self, st: &Stream, anchor: u32, pos: u32) -> Result<Option<Vec<u32>>> {
        let Some(p0) = self.bank.take() else {
            return Ok(None);
        };
        let nd = self.nb - 1;
        let off = match pos.checked_sub(p0).map(|o| o as usize) {
            Some(o) if o >= 1 && o < nd => o,
            _ => return Ok(None),
        };
        let (n, k, rank) = (nd - off, DF2_TOPK as usize, self.spec.selector_rank);
        let tp = self.pin.token.as_mut_slice();
        tp[0] = i32::try_from(anchor).map_err(|_| bad(format!("anchor {anchor}")))?;
        tp[1..=nd].fill(0);
        self.token.copy_prefix_from_pinned_async(&self.pin.token, nd + 1, st)?;
        let (ci, cv, gt) = (self.cand_i.view(off * k, n * k)?, self.cand_v.view(off * k, n * k)?, self.gate.view(off * rank, n * rank)?);
        self.ops.df2_select(st, &ci, &cv, &gt, &self.pred, &self.succ, rank as u32, self.spec.vocab as u32, &self.token, n as u32, 0.0, &mut self.chance, None)?;
        self.token.copy_range_to_pinned_async(1, n, &mut self.pin.token, 0, st)?;
        if self.floor.is_some() {
            self.chance.copy_range_to_pinned_async(0, n, &mut self.pin.chance, 0, st)?;
        }
        st.synchronize()?;
        let mut drafts: Vec<u32> = self.pin.token.as_slice()[..n].iter().map(|&t| t as u32).collect();
        self.cut_floor_pinned(&mut drafts);
        Ok(Some(drafts))
    }

    /// L1 (v3.0.428, `ASTRAL_Q4_DRAFT_TAIL`): forgets the last proposal (the context it came from is gone).
    pub fn drop_bank(&mut self) {
        self.bank = None;
    }
}

impl GpuDraft {
    /// Q4-18: copies the context ring (every layer's K, then every layer's V) into `dst`, allocated on first use. Every copy is
    /// allocated before `dst` takes any, and a `dst` of another shape is replaced, so a failed allocation leaves `dst` empty (the
    /// next save allocates again; [`GpuDraft::load_ring`] refuses it) and never a short ring that later saves would copy into.
    pub fn save_ring(&self, ctx: &std::sync::Arc<Context>, st: &Stream, dst: &mut Vec<DeviceBuffer<f32>>) -> Result<()> {
        let whole = dst.len() == self.kc.len() + self.vc.len() && dst.iter().zip(self.kc.iter().chain(&self.vc)).all(|(d, s)| d.len() == s.len());
        if !whole {
            dst.clear();
            *dst = self.kc.iter().chain(&self.vc).map(|b| DeviceBuffer::<f32>::zeroed(ctx, b.len())).collect::<Result<Vec<_>>>()?;
        }
        for (d, s) in dst.iter_mut().zip(self.kc.iter().chain(&self.vc)) {
            d.copy_from_device_async(s, st)?;
        }
        Ok(())
    }

    /// KV-1: the context ring's buffers (each layer's K, then each layer's V) and their length.
    pub fn ring_shape(&self) -> (usize, usize) {
        (2 * self.spec.layers, self.ring as usize * self.spec.kv_heads * self.spec.head_dim)
    }

    /// Lengths of the live context ring buffers (each layer's K, then each layer's V).
    pub fn ring_lens(&self) -> impl Iterator<Item = usize> + '_ {
        self.kc.iter().chain(&self.vc).map(DeviceBuffer::len)
    }

    /// KV-1: puts another conversation's context ring (K and V per layer) and the proposal graph captured on it in place of the
    /// current ones, which `ring` and `graph` then hold.
    pub fn exchange(&mut self, ring: &mut (Vec<DeviceBuffer<f32>>, Vec<DeviceBuffer<f32>>), graph: &mut Option<astral_gpu::GraphExec>) {
        std::mem::swap(&mut self.kc, &mut ring.0);
        std::mem::swap(&mut self.vc, &mut ring.1);
        std::mem::swap(&mut self.graph.1, graph);
        self.bank = None;
    }

    /// Device bytes of a [`GpuDraft::save_ring`] copy.
    pub fn ring_bytes(&self) -> usize {
        self.kc.iter().chain(&self.vc).map(DeviceBuffer::bytes).sum()
    }

    /// Q4-18: the context ring back from a [`GpuDraft::save_ring`] copy.
    pub fn load_ring(&mut self, st: &Stream, src: &[DeviceBuffer<f32>]) -> Result<()> {
        if src.len() != self.kc.len() + self.vc.len() {
            return Err(bad(format!("ring copy of {} buffers for {} layers", src.len(), self.kc.len())));
        }
        for (d, s) in self.kc.iter_mut().chain(self.vc.iter_mut()).zip(src) {
            d.copy_from_device_async(s, st)?;
        }
        Ok(())
    }

    /// Q4-24: the context ring back directly from host extents in `hs` (each layer's K, then each layer's V), on `st`.
    pub fn load_ring_from_host(&mut self, st: &Stream, hs: &HostStore, parts: &[(Extent, usize)]) -> Result<()> {
        self.drop_bank();
        if parts.len() != self.kc.len() + self.vc.len() {
            return Err(bad(format!("host ring copy of {} buffers for {} layers", parts.len(), self.kc.len())));
        }
        for (d, &(e, elems)) in self.kc.iter_mut().chain(self.vc.iter_mut()).zip(parts) {
            if elems != d.len() {
                return Err(bad(format!("host ring part of {elems} elements for {}", d.len())));
            }
            d.copy_range_from_host_async(0, hs.mem(e)?, e.off, elems, st)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    /// Values of at most 31, the largest of each block at 31, each product with the scale within half a step (and the scale's f16 rounding).
    #[test]
    fn q8_rows_become_six_bit_rows() {
        let q: Vec<i8> = (0..96).map(|i| if i < 64 { ((i * 37) % 255 - 127) as i8 } else { 0 }).collect();
        let d = [0.0123f32, 3.5e-4, 0.0].map(astral_quant::f32_to_f16);
        let (qs, sc): (Vec<u8>, Vec<u8>) = (q.iter().map(|v| *v as u8).collect(), d.iter().flat_map(|v| v.to_le_bytes()).collect());
        let (a, b) = super::q8_rows_max31(&qs, &sc);
        assert_eq!((a.len(), b.len()), (96, 6));
        for (i, blk) in a.chunks(32).enumerate() {
            let s = astral_quant::f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
            assert_eq!(blk.iter().map(|v| (*v as i8).unsigned_abs()).max(), Some(if i < 2 { 31 } else { 0 }));
            for (j, v) in blk.iter().enumerate() {
                let want = f32::from(q[32 * i + j]) * astral_quant::f16_to_f32(d[i]);
                assert!((f32::from(*v as i8) * s - want).abs() <= 0.5 * s * 1.05, "block {i} value {j}");
            }
        }
        assert!(astral_quant::pack_q6_rows(&a, 3, 32).is_ok());
    }
}
