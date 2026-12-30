// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Inkling 2 DSpark speculative decoding with the checkpoint's own draft (`mtp.safetensors`,
//! `mtp_config` in `config.json`).
//!
//! The draft is a 3-layer dense transformer. Each target token leaves four hidden states (the
//! residual stream entering layer visits 5, 23 and 41, and the final-norm output); every draft
//! layer mixes them (softmax of `fuse_weight`), normalises and projects them to its own K/V
//! cache ("context"). A draft step then runs one block of 8 tokens — the anchor (the last
//! accepted token, by its normalised target embedding) and 7 `mask_embed` rows at the next
//! positions — bidirectionally over that context, and a recurrent Markov head turns the 7 mask
//! outputs into drafted tokens left to right (greedy). The target verifies the anchor plus `k`
//! drafts in one batched pass; the short-conv states are rolled back to the accepted prefix.
//!
//! Matches vLLM's `Inkling2DSparkModel` (greedy): weights are Q8_0 here (BF16 there), and the
//! Markov head's `hidden_out` is folded into the target LM head (`fold = lm_head @ hidden_out`).

use crate::dflash2::{Df2, Df2Config};
use crate::inkling::{DenseWork, DevWork, Weights as TargetWeights};
use astral_core::{AstralError, Result};
use astral_gpu::{Context, Dev, DeviceBuffer, GraphExec, Stream};
use astral_kernels::dspark::{DevIndex, DsparkOps, HeadDst, KvRef, HEAD_DIM};
use astral_kernels::inkling::InklingOps;
use astral_kernels::ops::{Gemv, GemvMatrix, GemvType, MmaWork, MultiItem, QAct, QItem};
use astral_loader::safetensors::Safetensors;
use std::path::Path;
use std::sync::Arc;

fn bad(m: String) -> AstralError {
    AstralError::Invalid(m)
}

/// `mtp_config` of the checkpoint.
#[derive(Debug, Clone)]
pub struct DraftConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub inter: usize,
    pub rank: usize,
    pub eps: f32,
    pub theta: f32,
    pub window: u32,
    /// Tokens per draft block (anchor + masks).
    pub block: usize,
    pub local: Vec<bool>,
    /// Target layer visits whose input is a feature; the last entry is the final-norm output.
    pub taps: Vec<usize>,
}

/// A draft's sliding window from its config. The kernels compute key positions with signed 32 bits.
pub(crate) fn window(n: usize) -> Result<u32> {
    u32::try_from(n).ok().filter(|&n| n <= 1 << 20).ok_or_else(|| bad(format!("a sliding window of {n} tokens")))
}

/// The first three feature planes are written by first-match visit lookup.
/// Keep checkpoint order, but require a separate visit for each plane.
pub(crate) fn draft_taps(config: &serde_json::Value) -> Result<Vec<usize>> {
    let invalid = || bad("target_layer_ids must contain four distinct unsigned integers".into());
    let ids = config.get("target_layer_ids").and_then(|v| v.as_array()).ok_or_else(invalid)?;
    if ids.len() != 4 {
        return Err(invalid());
    }
    let mut taps = Vec::with_capacity(4);
    for id in ids {
        let visit = id.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(invalid)?;
        if taps.contains(&visit) {
            return Err(invalid());
        }
        taps.push(visit);
    }
    Ok(taps)
}

pub(crate) fn check_draft_visits(taps: &[usize], slots: usize) -> Result<()> {
    if taps.len() != 4 || taps.last() != Some(&slots) || taps[..3].iter().any(|&visit| visit >= slots) {
        return Err(bad(format!("target_layer_ids {taps:?} do not fit {slots} layer visits")));
    }
    Ok(())
}

impl DraftConfig {
    fn df2_shell(c: &Df2Config) -> Self {
        Self { hidden: c.hidden, layers: 0, heads: 1, kv_heads: 1, inter: 32, rank: 32, eps: c.eps, theta: c.theta, window: c.window, block: c.block, local: Vec::new(), taps: c.taps.clone() }
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("config.json"))?;
        let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| bad(format!("config.json: {e}")))?;
        let m = v.get("mtp_config").ok_or_else(|| bad("config.json has no mtp_config".into()))?;
        let u = |k: &str| m.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).ok_or_else(|| bad(format!("mtp_config.{k} missing")));
        let f = |k: &str| m.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).ok_or_else(|| bad(format!("mtp_config.{k} missing")));
        let list = |k: &str| -> Result<Vec<usize>> {
            m.get(k).and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).ok_or_else(|| bad(format!("mtp_config.{k} missing")))
        };
        let layers = u("num_hidden_layers")?;
        let local_ids = list("local_layer_ids")?;
        let c = Self {
            hidden: u("hidden_size")?,
            layers,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            inter: u("intermediate_size")?,
            rank: u("markov_rank")?,
            eps: f("rms_norm_eps")?,
            theta: f("rope_theta")?,
            window: window(u("sliding_window_size")?)?,
            block: u("block_size")?,
            local: (0..layers).map(|i| local_ids.contains(&i)).collect(),
            taps: draft_taps(m)?,
        };
        if c.layers == 0 || u("head_dim")? != HEAD_DIM as usize || c.block < 2 || m.get("markov_head_type").and_then(|x| x.as_str()) != Some("rnn_hidden") {
            return Err(bad(format!("unsupported mtp_config {m}")));
        }
        Ok(c)
    }
}

struct DraftLayer {
    wqkv: GemvMatrix,
    wo: GemvMatrix,
    wgu: GemvMatrix,
    wdown: GemvMatrix,
    wkv_ctx: GemvMatrix,
    in_ln: DeviceBuffer<f32>,
    post_ln: DeviceBuffer<f32>,
    dflare_norm: DeviceBuffer<f32>,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
    k_norm_ctx: DeviceBuffer<f32>,
}

/// The draft's weights on the GPU.
pub struct DraftWeights {
    pub cfg: DraftConfig,
    layers: Vec<DraftLayer>,
    /// `softmax(fuse_weight)` rows: one per layer, then the Markov head's.
    alpha: Vec<[f32; 4]>,
    mask_embed: Vec<f32>,
    norm: DeviceBuffer<f32>,
    mk_norm: DeviceBuffer<f32>,
    /// `rnn_proj` columns: [state | w1[prev]] (F32 3r x 2r), hidden (3r x d), f_rnn (3r x d).
    w_s: GemvMatrix,
    w_h: GemvMatrix,
    w_f: GemvMatrix,
    rnn_bias: DeviceBuffer<f32>,
    w1: DeviceBuffer<f32>,
    w1_rows: u32,
    /// `lm_head @ hidden_out.weight` (Q8_0, vocab x r) and `lm_head @ hidden_out.bias`.
    fold: GemvMatrix,
    fold_bias: DeviceBuffer<f32>,
    /// Opt-in (`ASTRAL_DRAFT_HEAD_FP4=1`): an NVFP4 copy of the target LM head for the draft's
    /// base logits. Measured no faster than the Q8_0 head on tensor cores, with slightly lower
    /// acceptance, so off by default. The target always verifies with its own head.
    head_fp4: Option<GemvMatrix>,
    pub bytes: usize,
}

pub(crate) fn q8(ctx: &Arc<Context>, x: &[f32], n: usize, k: usize) -> Result<GemvMatrix> {
    let (qs, aux) = astral_quant::quantize_q8_0_rows(x, n, k)?;
    GemvMatrix::upload(ctx, GemvType::Q8_0, n as u32, k as u32, 1, &qs, &aux, None)
}

pub(crate) fn f32m(ctx: &Arc<Context>, x: &[f32], n: usize, k: usize) -> Result<GemvMatrix> {
    let b: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    GemvMatrix::upload(ctx, GemvType::F32, n as u32, k as u32, 1, &b, &[], None)
}

/// The target's Q8_0 LM head re-encoded as NVFP4 (dequantised and quantised on the host, rows
/// split over the CPU cores).
fn head_to_nvfp4(ctx: &Arc<Context>, lm: &GemvMatrix) -> Result<GemvMatrix> {
    let (n, k) = (lm.n as usize, lm.k as usize);
    let qs = lm.qs.to_vec()?;
    let aux = lm.aux.to_vec()?;
    let threads = std::thread::available_parallelism().map_or(8, |p| p.get()).min(32);
    let per = n.div_ceil(threads);
    let parts: Vec<Result<Vec<u8>>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (qs, aux) = (&qs, &aux);
                sc.spawn(move || {
                    let (r0, r1) = (t * per, ((t + 1) * per).min(n));
                    let mut row = vec![0f32; k];
                    let mut blocks = Vec::with_capacity((r1.saturating_sub(r0)) * k / 64 * 36);
                    for r in r0..r1 {
                        for (c, v) in row.iter_mut().enumerate() {
                            let b = r * (k / 32) + c / 32;
                            let d = astral_quant::f16_to_f32(u16::from_le_bytes([aux[2 * b], aux[2 * b + 1]]));
                            *v = (qs[r * k + c] as i8) as f32 * d;
                        }
                        blocks.extend(astral_quant::quantize_nvfp4(&row)?);
                    }
                    Ok(blocks)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(bad("nvfp4 head: worker panicked".into())))).collect()
    });
    let mut blocks = Vec::with_capacity(n * k / 64 * 36);
    for p in parts {
        blocks.extend(p?);
    }
    let (q, a) = astral_quant::repack_nvfp4(&blocks)?;
    GemvMatrix::upload(ctx, GemvType::Nvfp4, n as u32, k as u32, 1, &q, &a, None)
}

/// Host-side words for one grouped dp4a work item (`rows <= QITEM_ROWS`): activation rows `x0 + r`
/// to output rows `r`.
pub(crate) fn item_words(rows: usize, x0: u32) -> Vec<u32> {
    let mut it = QItem { e: 0, n: rows as u32, ..Default::default() };
    for r in 0..rows {
        it.xi[r] = x0 + r as u32;
        it.yi[r] = r as u32;
    }
    QItem::words(&[it])
}

/// One grouped dp4a work item (rows <= 8): activation rows `x0 + r` to output rows `r`.
pub(crate) fn item(ctx: &Arc<Context>, rows: usize, x0: u32) -> Result<DeviceBuffer<u32>> {
    DeviceBuffer::from_slice(ctx, &item_words(rows, x0))
}

/// `y[t] = m x[t]` for the `rows` (<= 8) activation rows of `x`: the fused T-token GEMV when it
/// applies (Q8_0), else one grouped dp4a item (`items`).
pub(crate) fn mm_small(gemv: &Gemv, st: &Stream, m: &GemvMatrix, x: &QAct, rows: u32, y: &mut DeviceBuffer<f32>, items: &DeviceBuffer<u32>) -> Result<()> {
    let mut it = [MultiItem { m, x, y }];
    if gemv.small_mma() && m.ty == GemvType::Q8_0 && m.k.is_multiple_of(128) && x.slots >= rows {
        return gemv.launch_q_multi_mma(st, &mut it, rows);
    }
    if rows >= 2 && Gemv::multi_t_ok(&it, rows) {
        return gemv.launch_q_multi_t(st, &mut it, rows);
    }
    let [MultiItem { y, .. }] = it;
    gemv.launch_items(st, m, x, rows, y, rows, items, 1)
}

/// One draft K or V cache: f16, or f32 with `ASTRAL_DRAFT_KV_F32=1`. Sliding-window layers keep
/// only a ring of rows (`kv_rows`); the global layer keeps every position.
pub(crate) struct KvBuf {
    buf: DeviceBuffer<u16>,
    rows: u32,
    stride: u32,
    ring: bool,
    half: bool,
}

impl KvBuf {
    /// `(rows, ring)` from [`kv_rows`].
    pub(crate) fn new(ctx: &Arc<Context>, (rows, ring): (usize, bool), stride: usize, half: bool) -> Result<Self> {
        let buf = DeviceBuffer::zeroed(ctx, rows * stride * if half { 1 } else { 2 })?;
        Ok(Self { buf, rows: rows as u32, stride: stride as u32, ring, half })
    }

    pub(crate) fn r(&self) -> KvRef {
        KvRef { ptr: self.buf.device_ptr(), bytes: 2 * self.buf.len(), rows: self.rows, stride: self.stride, ring: self.ring, half: self.half }
    }
}

/// Cache rows of draft layer `l` and whether they form a ring: all `dcap` positions for a global
/// layer; for a sliding-window layer a ring that holds the block's window (`window + block` keys,
/// what the attention reads) and one whole context write (`tmax` rows, so no two rows of one
/// write share a slot), when that is smaller than `dcap`. `ASTRAL_DRAFT_KV_FULL=1` keeps every
/// position for all layers (the ring changes addressing only: same keys, same order,
/// bit-identical drafts).
fn kv_rows(c: &DraftConfig, l: usize, dcap: u32, tmax: usize) -> (usize, bool) {
    let ring = (c.window as usize + c.block).max(tmax);
    if c.local[l] && kv_ring() && ring < dcap as usize {
        (ring, true)
    } else {
        (dcap as usize, false)
    }
}

fn kv_ring() -> bool {
    astral_core::settings::var_os("ASTRAL_DRAFT_KV_FULL").is_none()
}

/// FP16 draft K/V by default (same drafts as f32 on the T21 workloads, at 16K and at 100K);
/// `ASTRAL_DRAFT_KV_F32=1` keeps f32.
pub(crate) fn kv_half() -> bool {
    astral_core::settings::var_os("ASTRAL_DRAFT_KV_F32").is_none()
}

/// Dense rows `(x0 + r, r)` for `r < rows`.
fn dense_work(ctx: &Arc<Context>, rows: usize, x0: u32) -> Result<DevWork> {
    let mut w = MmaWork::default();
    let pairs: Vec<(u32, u32)> = (0..rows as u32).map(|r| (x0 + r, r)).collect();
    w.push(0, &pairs);
    let mut d = DevWork::new(ctx, w.n_items() as usize, rows)?;
    d.upload(&w)?;
    Ok(d)
}

impl DraftWeights {
    /// A placeholder for a DFlash2 draft ([`Spec::df2`]) with its taps, block and hidden size.
    /// With no DSpark layers, [`Spec::new`] allocates only the shared verify-side buffers.
    pub fn shell(ctx: &Arc<Context>, c: &Df2Config) -> Result<Self> {
        let one = || f32m(ctx, &[0.0; 4], 1, 4);
        Ok(Self {
            cfg: DraftConfig::df2_shell(c),
            layers: Vec::new(),
            alpha: vec![[0.25; 4]],
            mask_embed: Vec::new(),
            norm: DeviceBuffer::zeroed(ctx, c.hidden)?,
            mk_norm: DeviceBuffer::zeroed(ctx, c.hidden)?,
            w_s: one()?,
            w_h: one()?,
            w_f: one()?,
            rnn_bias: DeviceBuffer::zeroed(ctx, 1)?,
            w1: DeviceBuffer::zeroed(ctx, 1)?,
            w1_rows: 1,
            fold: one()?,
            fold_bias: DeviceBuffer::zeroed(ctx, 1)?,
            head_fp4: None,
            bytes: 0,
        })
    }

    /// Loads `mtp.safetensors` from the native checkpoint directory `dir`, and folds the Markov
    /// head into the target's LM head on the GPU.
    pub fn load(ctx: &Arc<Context>, dir: &Path, target: &TargetWeights, gemv: &Gemv, ops: &DsparkOps) -> Result<Self> {
        let cfg = DraftConfig::from_dir(dir)?;
        check_draft_visits(&cfg.taps, target.cfg.n_slots())?;
        let st = Safetensors::open(dir.join("mtp.safetensors"))?;
        let get = |name: &str| -> Result<(Vec<f32>, Vec<u64>)> {
            let t = st.tensor(name).ok_or_else(|| bad(format!("mtp.safetensors: missing {name}")))?;
            Ok((st.read_f32(t)?, t.shape.clone()))
        };
        let vecd = |name: &str| -> Result<DeviceBuffer<f32>> { DeviceBuffer::from_slice(ctx, &get(name)?.0) };
        let (d, r) = (cfg.hidden, cfg.rank);
        let (qw, kvw) = (cfg.heads * HEAD_DIM as usize, cfg.kv_heads * HEAD_DIM as usize);
        let mut bytes = 0usize;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = |s: &str| format!("layers.{i}.{s}");
            let mut qkv = get(&p("self_attn.q_proj.weight"))?.0;
            qkv.extend(get(&p("self_attn.k_proj.weight"))?.0);
            qkv.extend(get(&p("self_attn.v_proj.weight"))?.0);
            let mut gu = get(&p("mlp.gate_proj.weight"))?.0;
            gu.extend(get(&p("mlp.up_proj.weight"))?.0);
            let mut kv = get(&p("self_attn.k_proj_ctx.weight"))?.0;
            kv.extend(get(&p("self_attn.v_proj_ctx.weight"))?.0);
            let l = DraftLayer {
                wqkv: q8(ctx, &qkv, qw + 2 * kvw, d)?,
                wo: q8(ctx, &get(&p("self_attn.o_proj.weight"))?.0, d, qw)?,
                wgu: q8(ctx, &gu, 2 * cfg.inter, d)?,
                wdown: q8(ctx, &get(&p("mlp.down_proj.weight"))?.0, d, cfg.inter)?,
                wkv_ctx: q8(ctx, &kv, 2 * kvw, d)?,
                in_ln: vecd(&p("input_layernorm.weight"))?,
                post_ln: vecd(&p("post_attention_layernorm.weight"))?,
                dflare_norm: vecd(&p("dflare_norm.weight"))?,
                q_norm: vecd(&p("self_attn.q_norm.weight"))?,
                k_norm: vecd(&p("self_attn.k_norm.weight"))?,
                k_norm_ctx: vecd(&p("self_attn.k_norm_ctx.weight"))?,
            };
            bytes += [&l.wqkv, &l.wo, &l.wgu, &l.wdown, &l.wkv_ctx].iter().map(|m| m.bytes()).sum::<usize>();
            layers.push(l);
        }
        let (fw, fshape) = get("fuse_weight")?;
        let taps = cfg.taps.len();
        if fshape != [cfg.layers as u64 + 1, taps as u64] {
            return Err(bad(format!("fuse_weight shape {fshape:?}")));
        }
        let alpha: Vec<[f32; 4]> = fw
            .chunks_exact(taps)
            .map(|row| {
                let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = row.iter().map(|x| (x - m).exp()).collect();
                let s: f32 = e.iter().sum();
                [e[0] / s, e[1] / s, e[2] / s, e[3] / s]
            })
            .collect();
        // rnn_proj [3r, 2r + 2d]: columns state | w1 | hidden | f_rnn.
        let (rp, rs) = get("markov_head.rnn_proj.weight")?;
        let cols = 2 * r + 2 * d;
        if rs != [3 * r as u64, cols as u64] {
            return Err(bad(format!("rnn_proj shape {rs:?}")));
        }
        let slice = |c0: usize, w: usize| -> Vec<f32> { rp.chunks_exact(cols).flat_map(|row| row[c0..c0 + w].to_vec()).collect() };
        let w_s = f32m(ctx, &slice(0, 2 * r), 3 * r, 2 * r)?;
        let w_h = f32m(ctx, &slice(2 * r, d), 3 * r, d)?;
        let w_f = f32m(ctx, &slice(2 * r + d, d), 3 * r, d)?;
        let (w1h, w1s) = get("markov_head.markov_w1.weight")?;
        if w1s.len() != 2 || w1s[1] != r as u64 || w1s[0] == 0 || w1s[0] > i32::MAX as u64 {
            return Err(bad(format!("markov_w1 shape {w1s:?}, expected [rows, {r}]")));
        }
        let w1_rows = w1s[0] as u32;
        let w1 = DeviceBuffer::from_slice(ctx, &w1h)?;
        bytes += w1.bytes() + w_s.bytes() + w_h.bytes() + w_f.bytes();

        // Fold hidden_out into the LM head: y[j] = lm_head @ x_j for the r columns of
        // hidden_out.weight [d, r] and its bias, as one tensor-core GEMM over r + 1 rows.
        let (how, hos) = get("markov_head.hidden_out.weight")?;
        let hob = get("markov_head.hidden_out.bias")?.0;
        if hos != [d as u64, r as u64] {
            return Err(bad(format!("hidden_out shape {hos:?}")));
        }
        let rows = r + 1;
        let mut xs = vec![0f32; rows * d];
        for c in 0..d {
            for j in 0..r {
                xs[j * d + c] = how[c * r + j];
            }
            xs[r * d + c] = hob[c];
        }
        let lm = &target.output;
        let vp = lm.n as usize;
        let fold_t = {
            let st = Stream::new(ctx)?;
            let x = DeviceBuffer::from_slice(ctx, &xs)?;
            let mut qa = QAct::with_f16(ctx, d as u32, rows as u32)?;
            ops.quant(&st, &x, d as u32, rows as u32, &mut qa)?;
            let work = dense_work(ctx, rows, 0)?;
            let mut y = DeviceBuffer::<f32>::zeroed(ctx, rows * vp)?;
            gemv.launch_mma(&st, lm, &qa, rows as u32, &mut y, rows as u32, &work.items, work.n_items, &work.xidx, &work.yidx, work.idx_len)?;
            st.synchronize()?;
            y.to_vec()?
        };
        let mut fold = vec![0f32; vp * r];
        for j in 0..r {
            let row = &fold_t[j * vp..(j + 1) * vp];
            for (v, &x) in row.iter().enumerate() {
                fold[v * r + j] = x;
            }
        }
        let fold = q8(ctx, &fold, vp, r)?;
        let head_fp4 =
            if astral_core::settings::var_os("ASTRAL_DRAFT_HEAD_FP4").is_some() && lm.ty == GemvType::Q8_0 && lm.n_mats == 1 && lm.k.is_multiple_of(64) { Some(head_to_nvfp4(ctx, lm)?) } else { None };
        bytes += head_fp4.as_ref().map_or(0, |m| m.bytes());
        let fold_bias = DeviceBuffer::from_slice(ctx, &fold_t[r * vp..])?;
        bytes += fold.bytes() + fold_bias.bytes();
        Ok(Self {
            layers,
            alpha,
            mask_embed: get("mask_embed")?.0,
            norm: vecd("norm.weight")?,
            mk_norm: vecd("markov_head.dflare_norm.weight")?,
            w_s,
            w_h,
            w_f,
            rnn_bias: vecd("markov_head.rnn_proj.bias")?,
            w1,
            w1_rows,
            fold,
            fold_bias,
            head_fp4,
            bytes,
            cfg,
        })
    }
}

/// T55d: default first position of the chance window.
pub const CHANCE_FROM_DEFAULT: usize = 32768;

/// T55 chance window: the selector-chance product a draft prefix must keep (in-sample best
/// worst-bucket tau on T55 W with at least one draft per round, `tools/t55/results/t55c_tau.txt`).
pub const CHANCE_TAU_DEFAULT: f64 = 0.65;

/// Adaptive draft length. The draft always proposes `kmax` tokens; each round verifies the
/// first `cur` of them. The policy keeps a decayed acceptance rate per draft position and the
/// measured round time per verified length, and picks the length with the most expected
/// tokens per millisecond. Acceptance is far from geometric (the first draft is accepted
/// much more often than later ones, and predictable stretches come in bursts), hence per
/// position.
#[derive(Debug, Clone)]
pub struct Policy {
    pub adaptive: bool,
    pub kmin: usize,
    pub kmax: usize,
    /// Drafts verified next round.
    pub cur: usize,
    att: Vec<f64>,
    acc: Vec<f64>,
    time_ms: Vec<f64>,
    decay: f64,
    /// "burst" (default): grow after a fully accepted round, shrink after an early reject;
    /// "model": expected tokens per millisecond from per-position rates.
    burst: bool,
    /// Burst rule: drafts added after a fully accepted round, and the shrink rule after an
    /// early reject ("dec": one fewer, "jump": accepted + 1, "half": halfway between).
    grow: usize,
    shrink: u8,
    /// T55 (default for adaptive drafting; `ASTRAL_SPEC_POLICY=burst` or `=model` turns it off): greedy
    /// DFlash2 requests verify the longest draft prefix whose selector chances multiply to at least
    /// `tau` (`ASTRAL_SPEC_TAU`), at least one draft; sampled requests and DSpark keep the burst rule
    /// (`enable_spec` clears the flag for a DSpark draft).
    /// `chance` is the current request's mode, set by `spec_begin` from [`Policy::chance_for`].
    pub chance: bool,
    /// The chance window is configured (adaptive drafting with the DFlash2 draft).
    pub chance_on: bool,
    /// T55d: first decode position that takes the chance window (`ASTRAL_SPEC_CHANCE_FROM`, default
    /// 32,768; 0 gives every greedy request the window, as T55c did).
    pub chance_from: usize,
    tau: f64,
}

impl Policy {
    /// Drafts the round that verifies `k` must leave for the next one (the longest the policy
    /// can pick after it).
    pub fn drafts_after(&self, k: usize) -> usize {
        if self.chance {
            // The window needs every draft's chance.
            self.kmax
        } else if self.adaptive && self.burst {
            (k + self.grow).min(self.kmax)
        } else {
            self.kmax
        }
    }

    pub fn new(kmax: usize, adaptive: bool) -> Self {
        let env = |k: &str, d: f64| astral_core::settings::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let kmin = (env("ASTRAL_SPEC_KMIN", 2.0) as usize).clamp(1, kmax);
        Self {
            adaptive,
            kmin,
            kmax,
            cur: if adaptive { 3.clamp(kmin, kmax) } else { kmax },
            att: vec![0.0; kmax + 1],
            acc: vec![0.0; kmax + 1],
            time_ms: vec![0.0; kmax + 1],
            decay: env("ASTRAL_SPEC_DECAY", 0.9),
            burst: astral_core::settings::var("ASTRAL_SPEC_POLICY").map_or(true, |v| v != "model"),
            grow: (env("ASTRAL_SPEC_GROW", 1.0) as usize).max(1),
            shrink: match astral_core::settings::var("ASTRAL_SPEC_SHRINK").as_deref() {
                Ok("jump") => 1,
                Ok("half") => 2,
                _ => 0,
            },
            chance: false,
            chance_on: adaptive && astral_core::settings::var("ASTRAL_SPEC_POLICY").map_or(true, |v| v == "chance"),
            chance_from: env("ASTRAL_SPEC_CHANCE_FROM", CHANCE_FROM_DEFAULT as f64) as usize,
            tau: env("ASTRAL_SPEC_TAU", CHANCE_TAU_DEFAULT),
        }
    }

    /// Whether a request decoding from position `pos` takes the chance window: configured on, greedy,
    /// and `pos >= chance_from` (T55d measured the gain only there; short contexts stay on the burst rule).
    pub fn chance_for(&self, pos: usize, sampled: bool) -> bool {
        self.chance_on && !sampled && pos >= self.chance_from
    }

    /// The shortest round the policy can pick (round graphs are captured from it to `kmax`).
    pub fn kfloor(&self) -> usize {
        if self.chance {
            1
        } else {
            self.kmin
        }
    }

    /// Chance window: the longest prefix of the drafts whose selector chances multiply to at
    /// least tau, at least one draft and at most `kmax`.
    pub fn window(&self, chance: &[f32]) -> usize {
        let mut prod = 1.0f64;
        let mut l = 0;
        for &c in chance.iter().take(self.kmax) {
            prod *= c as f64;
            if prod < self.tau {
                break;
            }
            l += 1;
        }
        l.clamp(1, self.kmax)
    }

    /// Acceptance rate of draft position `i` given all earlier drafts were accepted (a weak
    /// prior keeps unexplored positions worth trying).
    fn rate(&self, i: usize) -> f64 {
        const PRIOR: f64 = 0.6;
        const W: f64 = 1.0;
        (self.acc[i] + PRIOR * W) / (self.att[i] + W)
    }

    /// Round time of verifying `k` drafts: measured, else a linear model fitted to what is
    /// measured (about 7.4 + 0.9 k ms on an H100 PCIe), scaled to this machine.
    fn cost(&self, k: usize) -> f64 {
        if self.time_ms[k] > 0.0 {
            return self.time_ms[k];
        }
        let model = |k: usize| 7.4 + 0.9 * k as f64;
        let known: Vec<(f64, f64)> = (1..=self.kmax).filter(|&i| self.time_ms[i] > 0.0).map(|i| (self.time_ms[i], model(i))).collect();
        let scale = if known.is_empty() { 1.0 } else { known.iter().map(|(t, m)| t / m).sum::<f64>() / known.len() as f64 };
        model(k) * scale
    }

    /// Records a round that verified `k` drafts, accepted `j` of them and took `ms`.
    pub fn update(&mut self, k: usize, j: usize, ms: f64) {
        for i in 1..=self.kmax {
            self.att[i] *= self.decay;
            self.acc[i] *= self.decay;
        }
        for i in 1..=(j + 1).min(k) {
            self.att[i] += 1.0;
            if i <= j {
                self.acc[i] += 1.0;
            }
        }
        let t = &mut self.time_ms[k];
        *t = if *t > 0.0 { 0.8 * *t + 0.2 * ms } else { ms };
        if self.adaptive {
            self.cur = if self.burst {
                // Predictable text comes in runs: follow them up, back off on early rejects.
                if j == k {
                    (k + self.grow).min(self.kmax)
                } else if j + 1 < k {
                    let to = match self.shrink {
                        1 => j + 1,
                        2 => (k + j).div_ceil(2),
                        _ => k - 1,
                    };
                    to.clamp(self.kmin, self.kmax)
                } else {
                    k
                }
            } else {
                self.choose()
            };
        }
    }

    /// The length with the most expected tokens per millisecond.
    fn choose(&self) -> usize {
        let (mut best, mut best_rate) = (self.cur, 0.0);
        let mut p = 1.0;
        let mut expected = 1.0;
        for k in 1..=self.kmax {
            p *= self.rate(k);
            expected += p;
            if k < self.kmin {
                continue;
            }
            let r = expected / self.cost(k);
            if r > best_rate {
                best_rate = r;
                best = k;
            }
        }
        best
    }
}

/// Counters of a speculative run.
#[derive(Debug, Default, Clone, Copy)]
pub struct SpecStats {
    pub rounds: u64,
    /// Drafted tokens the target accepted.
    pub accepted: u64,
    pub drafted: u64,
}

/// Larger DSpark-only buffer sizes. The zero-layer DFlash2 shell requires none of them.
#[derive(Debug, PartialEq, Eq)]
struct DsparkScratchPlan {
    context_mix: usize,
    context_kv: usize,
    activation_rows: usize,
    base_logits: usize,
}

impl DsparkScratchPlan {
    fn for_config(c: &DraftConfig, tmax: usize, vocab_padded: usize) -> Option<Self> {
        (c.layers != 0).then(|| Self {
            context_mix: tmax * c.hidden,
            context_kv: tmax * 2 * c.kv_heads * HEAD_DIM as usize,
            activation_rows: tmax.max(c.block),
            base_logits: (c.block - 1) * vocab_padded,
        })
    }
}

struct DsparkScratch {
    /// Draft K / V caches per layer (see [`KvBuf`]).
    kc: Vec<KvBuf>,
    vc: Vec<KvBuf>,
    xin: DeviceBuffer<f32>,
    res: DeviceBuffer<f32>,
    hid: DeviceBuffer<f32>,
    tmp: DeviceBuffer<f32>,
    mlp: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    att: DeviceBuffer<f32>,
    gu: DeviceBuffer<f32>,
    qa_d: QAct,
    qa_o: QAct,
    qa_f: QAct,
    qa_lat: QAct,
    qa_h: QAct,
    ctxmix: DeviceBuffer<f32>,
    kvctx: DeviceBuffer<f32>,
    base: DeviceBuffer<f32>,
    fmix: DeviceBuffer<f32>,
    fnorm: DeviceBuffer<f32>,
    emb: DeviceBuffer<f32>,
    cf: DeviceBuffer<f32>,
    ch: DeviceBuffer<f32>,
    x2r: DeviceBuffer<f32>,
    raw: DeviceBuffer<f32>,
    state: DeviceBuffer<f32>,
    zero_ids: DeviceBuffer<i32>,
    items_blk: DeviceBuffer<u32>,
    /// Grouped items of 1..=k rows (index n - 1), for the draft head.
    items_head_n: Vec<DeviceBuffer<u32>>,
    /// Grouped items of 1..=k + 1 rows (index rows - 1), for verify-pass context ingest.
    items_ctxv: Vec<DeviceBuffer<u32>>,
}

impl DsparkScratch {
    fn new(ctx: &Arc<Context>, w: &DraftWeights, plan: DsparkScratchPlan, k: usize, tmax: usize, capacity: u32) -> Result<Self> {
        let c = &w.cfg;
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, n);
        let (d, nb, r) = (c.hidden, c.block, c.rank);
        let (qw, kvw) = (c.heads * HEAD_DIM as usize, c.kv_heads * HEAD_DIM as usize);
        let mut xin = vec![0f32; nb * d];
        for row in 1..nb {
            xin[row * d..(row + 1) * d].copy_from_slice(&w.mask_embed);
        }
        Ok(Self {
            kc: (0..c.layers).map(|l| KvBuf::new(ctx, kv_rows(c, l, capacity, tmax), kvw, kv_half())).collect::<Result<_>>()?,
            vc: (0..c.layers).map(|l| KvBuf::new(ctx, kv_rows(c, l, capacity, tmax), kvw, kv_half())).collect::<Result<_>>()?,
            xin: DeviceBuffer::from_slice(ctx, &xin)?,
            res: z(nb * d)?,
            hid: z(nb * d)?,
            tmp: z(nb * d)?,
            mlp: z(nb * d)?,
            qkv: z(nb * (qw + 2 * kvw))?,
            att: z(nb * qw)?,
            gu: z(nb * 2 * c.inter)?,
            qa_d: QAct::with_f16(ctx, d as u32, plan.activation_rows as u32)?,
            qa_o: QAct::with_f16(ctx, qw as u32, nb as u32)?,
            qa_f: QAct::with_f16(ctx, c.inter as u32, nb as u32)?,
            qa_lat: QAct::new(ctx, r as u32, 1)?,
            qa_h: QAct::new(ctx, d as u32, nb as u32)?,
            ctxmix: z(plan.context_mix)?,
            kvctx: z(plan.context_kv)?,
            base: z(plan.base_logits)?,
            fmix: z(d)?,
            fnorm: z(d)?,
            emb: z(d)?,
            cf: z(3 * r)?,
            ch: z((nb - 1) * 3 * r)?,
            x2r: z(2 * r)?,
            raw: z(3 * r)?,
            state: z(r)?,
            zero_ids: DeviceBuffer::zeroed(ctx, nb)?,
            items_blk: item(ctx, nb, 0)?,
            items_head_n: (1..=k).map(|n| item(ctx, n, 0)).collect::<Result<_>>()?,
            items_ctxv: (1..=k + 1).map(|n| item(ctx, n, 0)).collect::<Result<_>>()?,
        })
    }
}

/// Speculative-decoding state of a [`crate::inkling::Session`]: the draft, its KV cache and
/// the verify-side buffers the target's forward pass fills.
pub struct Spec {
    /// Drafted tokens verified per round (1..block).
    pub k: usize,
    pub w: DraftWeights,
    pub ops: DsparkOps,
    pub(crate) tmax: usize,
    pub(crate) capacity: u32,
    /// The DFlash2 draft, when enabled: it replaces the DSpark context ingest and draft step.
    pub df2: Option<Box<Df2>>,
    /// Target features `[4][tmax][dim]`.
    pub(crate) feats: DeviceBuffer<f32>,
    /// Per target slot: the short-conv inputs of the verified tokens (`[4 sites][k + 1][channels]`).
    pub(crate) hist: Vec<DeviceBuffer<f32>>,
    pub(crate) table: DeviceBuffer<u64>,
    pub(crate) entries: u32,
    pub(crate) max_ch: u32,
    pub(crate) logits_all: DeviceBuffer<f32>,
    pub(crate) next_all: DeviceBuffer<i32>,
    pub(crate) out: DeviceBuffer<i32>,
    pub(crate) info: DeviceBuffer<i32>,
    dspark: Option<DsparkScratch>,
    /// Multi-block argmax partials (`[8][ARGMAX_PARTS]`).
    pub(crate) part_v: DeviceBuffer<f32>,
    pub(crate) part_i: DeviceBuffer<u32>,
    pub(crate) work_pf: DevWork,
    /// Row count currently uploaded in `work_pf` (`0` before the first upload).
    pub(crate) work_pf_rows: usize,
    /// Immutable per-length dense worklist bundles for verification row counts `1..=k + 1` (index `nv - 1`).
    pub(crate) dense_work: Vec<DenseWork>,
    /// Cached CUDA graph for full `tmax`-row draft context ingest (`store_ctx`).
    pub(crate) prefill_ctx_graph: Option<GraphExec>,
    /// Round graphs by the number of drafts verified (index k, 1..=self.k).
    pub(crate) rounds: Vec<Option<GraphExec>>,
    /// Round graphs of the other chance mode, swapped with `rounds` when a request changes mode.
    pub(crate) rounds_other: Vec<Option<GraphExec>>,
    pub(crate) first: Option<GraphExec>,
    /// Chooses how many of the drafted tokens each round verifies.
    pub policy: Policy,
    /// Diagnostics: accept against this fixed sequence (token by position) instead of the
    /// target's picks (set before the round graph is captured).
    pub forced: Option<DeviceBuffer<i32>>,
    pub(crate) forced_host: Vec<u32>,
    /// Rows of the last prefill chunk (its last row is the newest committed token's features).
    pub(crate) last_rows: usize,
    /// Rows of the last verify pass (the later rows of `logits_all` are stale).
    pub(crate) last_verified: usize,
    pub stats: SpecStats,
    /// Diagnostics: one JSON line per round (`ASTRAL_SPEC_LOG=<file>`, appended): context
    /// position before the round, drafts verified, drafts accepted, wall time.
    pub(crate) log: Option<std::io::BufWriter<std::fs::File>>,
}

impl Spec {
    /// Buffers for a target with `tmax`-token passes, `capacity` positions and `slots` layer
    /// slots of conv `channels` (`kvw` + `kvw` + `dim` + `dim`), verifying `k` drafts per round.
    #[allow(clippy::too_many_arguments)]
    pub fn new(ctx: &Arc<Context>, w: DraftWeights, ops: DsparkOps, k: usize, tmax: usize, capacity: u32, slots: usize, target_kvw: usize, target_dim: usize, vocab_padded: usize) -> Result<Self> {
        let c = &w.cfg;
        if k == 0 || k >= c.block || c.block > astral_kernels::ops::QITEM_ROWS {
            return Err(bad(format!("speculative tokens {k} outside 1..{}", c.block)));
        }
        if c.hidden != target_dim {
            return Err(bad(format!("draft hidden {} != target {}", c.hidden, target_dim)));
        }
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(ctx, n);
        let (d, nb) = (c.hidden, c.block);
        let vmax = k + 1;
        let dcap = capacity + nb as u32 + 8;
        let dspark = DsparkScratchPlan::for_config(c, tmax, vocab_padded).map(|plan| DsparkScratch::new(ctx, &w, plan, k, tmax, dcap)).transpose()?;
        let hist_len = vmax * (2 * target_kvw + 2 * target_dim);
        Ok(Self {
            k,
            tmax,
            capacity: dcap,
            feats: z(4 * tmax * d)?,
            hist: (0..slots).map(|_| z(hist_len)).collect::<Result<_>>()?,
            table: DeviceBuffer::zeroed(ctx, 3 * 4 * slots)?,
            entries: 0,
            max_ch: 0,
            logits_all: z(vmax * vocab_padded)?,
            next_all: DeviceBuffer::zeroed(ctx, vmax.max(8))?,
            out: DeviceBuffer::zeroed(ctx, vmax + 2)?,
            info: DeviceBuffer::zeroed(ctx, 4)?,
            dspark,
            part_v: z(8 * astral_kernels::dspark::ARGMAX_PARTS as usize)?,
            part_i: DeviceBuffer::zeroed(ctx, 8 * astral_kernels::dspark::ARGMAX_PARTS as usize)?,
            work_pf: DevWork::new(ctx, tmax.div_ceil(astral_kernels::ops::MMA_TOKENS), tmax)?,
            work_pf_rows: 0,
            dense_work: Vec::new(),
            prefill_ctx_graph: None,
            rounds: (0..=k).map(|_| None).collect(),
            rounds_other: (0..=k).map(|_| None).collect(),
            first: None,
            policy: Policy::new(k, astral_core::settings::var_os("ASTRAL_SPEC_FIXED").is_none()),
            last_rows: 1,
            last_verified: 0,
            forced: None,
            forced_host: Vec::new(),
            stats: SpecStats::default(),
            log: None,
            df2: None,
            ops,
            w,
        })
    }

    /// Allocates and uploads immutable per-length dense worklists for `1..=k + 1` rows once.
    pub(crate) fn ensure_dense_work(&mut self, ctx: &Arc<Context>) -> Result<()> {
        if self.dense_work.is_empty() {
            let vmax = self.k + 1;
            self.dense_work = (1..=vmax).map(|nv| DenseWork::new(ctx, nv)).collect::<Result<_>>()?;
        }
        Ok(())
    }

    /// The K/V rings of the draft's layers, which later rounds overwrite (full caches only grow and are left out).
    pub(crate) fn ring_bufs(&mut self) -> Vec<&mut DeviceBuffer<u16>> {
        let bufs: Vec<&mut KvBuf> = match (self.df2.as_deref_mut(), self.dspark.as_mut()) {
            (Some(df), _) => df.kv_bufs().collect(),
            (None, Some(ds)) => ds.kc.iter_mut().chain(&mut ds.vc).collect(),
            (None, None) => Vec::new(),
        };
        bufs.into_iter().filter(|b| b.ring).map(|b| &mut b.buf).collect()
    }

    /// Writes the draft's context K/V for `rows` target tokens (feature rows `0..rows`) at
    /// positions `pos..`; `verify` selects the matching `rows`-row work item, else `work_pf`
    /// (uploaded by the caller for `rows`).
    pub(crate) fn store_ctx(&mut self, st: &Stream, gemv: &Gemv, rows: usize, pos: DevIndex, verify: bool) -> Result<()> {
        if let Some(df) = self.df2.as_deref_mut() {
            return df.store_ctx(st, gemv, &self.ops, &self.feats, self.tmax, rows, pos, verify, &self.work_pf);
        }
        let ds = self.dspark.as_mut().ok_or_else(|| bad("DFlash2 draft is not initialized".into()))?;
        let ctx_items = if verify {
            let idx = rows.checked_sub(1).ok_or_else(|| bad("store_ctx: 0 rows".into()))?;
            Some(ds.items_ctxv.get(idx).ok_or_else(|| bad(format!("store_ctx: rows {rows} exceeds {}", ds.items_ctxv.len())))?)
        } else {
            None
        };
        let c = &self.w.cfg;
        let (d, kvh) = (c.hidden, c.kv_heads as u32);
        let kvw = kvh * HEAD_DIM;
        let tap = self.tmax * d;
        for l in 0..c.layers {
            let lw = &self.w.layers[l];
            self.ops.mix4(st, &self.feats, tap, None, self.w.alpha[l], &mut ds.ctxmix, rows as u32, d as u32)?;
            self.ops.add_rms_q8(st, ds.ctxmix.dptr(), ds.ctxmix.len(), None, None, &lw.dflare_norm, None, Some(&mut ds.qa_d), rows as u32, d as u32, c.eps)?;
            if let Some(items) = ctx_items {
                mm_small(gemv, st, &lw.wkv_ctx, &ds.qa_d, rows as u32, &mut ds.kvctx, items)?;
            } else {
                let wk = &self.work_pf;
                gemv.launch_mma(st, &lw.wkv_ctx, &ds.qa_d, rows as u32, &mut ds.kvctx, rows as u32, &wk.items, wk.n_items, &wk.xidx, &wk.yidx, wk.idx_len)?;
            }
            let kp = ds.kvctx.dptr();
            self.ops.head_prep(st, kp, 2 * kvw, HeadDst::Cache(ds.kc[l].r()), Some(&lw.k_norm_ctx), true, pos, rows as u32, kvh, c.theta, c.eps)?;
            self.ops.head_prep(st, kp + 4 * kvw as u64, 2 * kvw, HeadDst::Cache(ds.vc[l].r()), None, false, pos, rows as u32, kvh, c.theta, c.eps)?;
        }
        Ok(())
    }

    /// One draft step: the block for anchor `token[0]` at position `info[2]`, with the Markov
    /// context from feature row `info[1]`; writes the `k` drafts to `token[1..=k]`.
    /// `n` (1..=k) drafts are made; the rest of `token[1..=k]` keeps stale values the next
    /// round does not verify. `smp` (the target's sampling words) feeds DFlash2's C1K selector.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft(&mut self, st: &Stream, gemv: &Gemv, iops: &InklingOps, tw: &TargetWeights, token: &DeviceBuffer<i32>, smp: &DeviceBuffer<u32>, n: usize) -> Result<()> {
        let n = n.clamp(1, self.k);
        if let Some(df) = self.df2.as_deref_mut() {
            return df.draft(st, gemv, &self.ops, iops, tw, token, &self.info, smp, n);
        }
        let ds = self.dspark.as_mut().ok_or_else(|| bad("DFlash2 draft is not initialized".into()))?;
        let c = &self.w.cfg;
        let (d, nb, r) = (c.hidden, c.block, c.rank);
        let (du, nbu) = (d as u32, nb as u32);
        let (heads, kvh) = (c.heads as u32, c.kv_heads as u32);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        let qkvw = qw + 2 * kvw;
        let start = DevIndex::of(&self.info, 2)?;
        let tap = self.tmax * d;
        // Markov context: the last committed token's features.
        self.ops.mix4(st, &self.feats, tap, Some(DevIndex::of(&self.info, 1)?), self.w.alpha[c.layers], &mut ds.fmix, 1, du)?;
        self.ops.add_rms_q8(st, ds.fmix.dptr(), d, None, None, &self.w.mk_norm, Some(&mut ds.fnorm), None, 1, du, c.eps)?;
        gemv.launch(st, &self.w.w_f, &ds.fnorm, 0, &mut ds.cf)?;
        // Block input: the anchor's normalised target embedding, then the masks (fixed rows).
        iops.embed(st, &tw.tok_embd, token, &mut ds.emb, 1)?;
        self.ops.add_rms_q8(st, ds.emb.dptr(), d, None, None, &tw.tok_norm, Some(&mut ds.xin.view_mut(0, d)?), None, 1, du, tw.cfg.rms_eps)?;
        let blk = &ds.items_blk;
        for l in 0..c.layers {
            let lw = &self.w.layers[l];
            let (x, add) = if l == 0 { (ds.xin.dptr(), None) } else { (ds.res.dptr(), Some(&ds.mlp as &dyn Dev<f32>)) };
            self.ops.add_rms_q8(st, x, nb * d, add, Some(ds.res.dptr()), &lw.in_ln, None, Some(&mut ds.qa_d), nbu, du, c.eps)?;
            mm_small(gemv, st, &lw.wqkv, &ds.qa_d, nbu, &mut ds.qkv, blk)?;
            let qp = ds.qkv.dptr();
            self.ops.head_prep(st, qp, qkvw, HeadDst::Rows { buf: &mut ds.qkv, stride: qkvw }, Some(&lw.q_norm), true, start, nbu, heads, c.theta, c.eps)?;
            self.ops.head_prep(st, qp + 4 * qw as u64, qkvw, HeadDst::Cache(ds.kc[l].r()), Some(&lw.k_norm), true, start, nbu, kvh, c.theta, c.eps)?;
            self.ops.head_prep(st, qp + 4 * (qw + kvw) as u64, qkvw, HeadDst::Cache(ds.vc[l].r()), None, false, start, nbu, kvh, c.theta, c.eps)?;
            let window = if c.local[l] { c.window + nbu } else { 0 };
            self.ops.attn(st, qp, qkvw, ds.kc[l].r(), ds.vc[l].r(), &mut ds.att, start, nbu, heads, kvh, window, self.capacity, false)?;
            self.ops.quant(st, &ds.att, qw, nbu, &mut ds.qa_o)?;
            mm_small(gemv, st, &lw.wo, &ds.qa_o, nbu, &mut ds.tmp, blk)?;
            self.ops.add_rms_q8(st, ds.res.dptr(), nb * d, Some(&ds.tmp), Some(ds.res.dptr()), &lw.post_ln, None, Some(&mut ds.qa_d), nbu, du, c.eps)?;
            mm_small(gemv, st, &lw.wgu, &ds.qa_d, nbu, &mut ds.gu, blk)?;
            self.ops.swiglu_q8(st, &ds.gu, nbu, &mut ds.qa_f)?;
            mm_small(gemv, st, &lw.wdown, &ds.qa_f, nbu, &mut ds.mlp, blk)?;
        }
        self.ops.add_rms_q8(st, ds.res.dptr(), nb * d, Some(&ds.mlp), Some(ds.res.dptr()), &self.w.norm, Some(&mut ds.hid), Some(&mut ds.qa_d), nbu, du, c.eps)?;
        // Base logits of the mask rows (block rows 1..nb), and their rnn_proj hidden terms.
        // Only the k mask rows that are drafted from (block rows 1..=k).
        let kr = n as u32;
        self.ops.quant(st, &ds.hid.view(d, n * d)?, du, kr, &mut ds.qa_h)?;
        match &self.w.head_fp4 {
            Some(h) => gemv.launch_items(st, h, &ds.qa_h, kr, &mut ds.base, kr, &ds.items_head_n[n - 1], 1)?,
            None => mm_small(gemv, st, &tw.output, &ds.qa_h, kr, &mut ds.base, &ds.items_head_n[n - 1])?,
        }
        gemv.launch_ids(st, &self.w.w_h, &ds.hid.view(d, n * d)?, du, &mut ds.ch, &ds.zero_ids.view(0, n)?)?;
        // Sequential Markov head (greedy).
        let vp = tw.output.n as usize;
        let vocab = tw.cfg.vocab as u32;
        for i in 0..n {
            self.ops.markov_in(st, &ds.state, &self.w.w1, DevIndex::of(token, i as u32)?, self.w.w1_rows, i == 0, &mut ds.x2r, r as u32)?;
            gemv.launch(st, &self.w.w_s, &ds.x2r, 0, &mut ds.raw)?;
            self.ops.markov_gate(st, &ds.raw, &ds.ch.view(i * 3 * r, 3 * r)?, &ds.cf, &self.w.rnn_bias, &mut ds.state, i == 0, &mut ds.qa_lat)?;
            self.ops.fold_argmax(st, &self.w.fold, &ds.qa_lat, &ds.base.view(i * vp, vp)?, &self.w.fold_bias, vocab, &mut self.part_v, &mut self.part_i, DevIndex::of(token, i as u32 + 1)?)?;
        }
        Ok(())
    }
}

/// Offsets (floats) of the four short-conv sites in a slot's `hist` buffer for `rows` rows:
/// K, V (`kvw` channels each), attention output and FFN output (`dim` each).
pub(crate) fn hist_offsets(rows: usize, kvw: usize, dim: usize) -> [usize; 4] {
    [0, rows * kvw, 2 * rows * kvw, 2 * rows * kvw + rows * dim]
}

#[cfg(test)]
mod draft_taps_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn final_stream_follows_all_three_visits() {
        assert!(check_draft_visits(&[7, 0, 2, 8], 8).is_ok());
        for taps in [[8, 0, 2, 8], [0, 9, 2, 8], [0, 1, 9, 8], [0, 1, 2, 7], [0, 1, 2, 9]] {
            assert!(check_draft_visits(&taps, 8).is_err(), "{taps:?}");
        }
    }

    #[test]
    fn both_checkpoint_formats_preserve_order_and_reject_invalid_ids() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("astral-taps-{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let mut config = json!({
            "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 1,
            "num_key_value_heads": 1, "intermediate_size": 64, "head_dim": HEAD_DIM,
            "rms_norm_eps": 1e-5, "sliding_window": 128, "block_size": 4,
            "mask_token_id": 1, "selector_rank": 32, "conv_kernel_size": 2,
            "conv_group_size": 16, "selector_top_k": astral_kernels::dspark::DF2_TOPK,
            "selector_softcap_mode": "after_correction", "local_layer_ids": [],
            "markov_head_type": "rnn_hidden", "markov_rank": 32,
            "rope_theta": 10000, "sliding_window_size": 128
        });
        let path = dir.join("config.json");
        for ids in [
            json!([7, 0, 2, 8]),
            json!([0, 1, 2]),
            json!([0, 1, 2, 3, 8]),
            json!([0, null, 1, 2, 8]),
            json!([0, "1", 2, 8]),
            json!([0, -1, 2, 8]),
            json!([0, 1.5, 2, 8]),
            json!([0, 0, 2, 8]),
            json!([0, 2, 0, 8]),
            json!([0, 2, 2, 8]),
            json!([0, 1, 8, 8]),
            json!(null),
        ] {
            config["target_layer_ids"] = ids.clone();
            let mut root = config.clone();
            root["dflash_config"] = config.clone();
            root["mtp_config"] = config.clone();
            std::fs::write(&path, root.to_string())?;
            let df = Df2Config::from_dir(&dir);
            let ds = DraftConfig::from_dir(&dir);
            if ids == json!([7, 0, 2, 8]) {
                assert_eq!(df?.unwrap().taps, [7, 0, 2, 8]);
                assert_eq!(ds?.taps, [7, 0, 2, 8]);
            } else {
                assert!(df.is_err(), "DFlash2 accepted {ids}");
                assert!(ds.is_err(), "DSpark accepted {ids}");
            }
        }
        std::fs::remove_file(path)?;
        std::fs::remove_dir(dir)?;
        Ok(())
    }
}

#[cfg(test)]
mod scratch_tests {
    use super::*;

    #[test]
    fn chance_window_follows_the_chance_product() {
        let mut p = Policy::new(7, true);
        p.tau = 0.65;
        // 0.9, 0.81, 0.729, then 0.3645 < 0.65.
        assert_eq!(p.window(&[0.9, 0.9, 0.9, 0.5, 1.0, 1.0, 1.0]), 3);
        assert_eq!(p.window(&[1.0; 7]), 7);
        // A weak first draft still verifies one.
        assert_eq!(p.window(&[0.3, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), 1);
        // Only kmax chances count.
        let q = Policy::new(3, true);
        assert_eq!(q.window(&[1.0; 7]), 3);
        p.tau = 0.0;
        assert_eq!(p.window(&[0.01; 7]), 7);
        // T55c / T55d: configured on by default for adaptive drafting, never for a fixed k; a request
        // takes it when greedy and decoding from position chance_from (32,768) on.
        if astral_core::settings::var_os("ASTRAL_SPEC_POLICY").is_none() && astral_core::settings::var_os("ASTRAL_SPEC_CHANCE_FROM").is_none() {
            let p = Policy::new(7, true);
            assert!(p.chance_on && !p.chance && p.chance_from == 32768);
            assert!(!Policy::new(7, false).chance_on);
            assert!(p.chance_for(32768, false) && p.chance_for(200_000, false));
            assert!(!p.chance_for(32767, false) && !p.chance_for(40_000, true));
            assert!(!Policy::new(7, false).chance_for(40_000, false));
        }
    }

    #[test]
    fn dflash2_shell_skips_dspark_scratch_at_inkling2_shape() {
        let cfg = Df2Config {
            hidden: 2304,
            layers: 5,
            heads: 24,
            kv_heads: 8,
            inter: 1152,
            eps: 1e-5,
            theta: 10000.0,
            window: 2048,
            block: 8,
            mask_token: 0,
            rank: 256,
            cap: 30.0,
            taps: vec![5, 23, 41, 48],
        };
        let shell = DraftConfig::df2_shell(&cfg);
        assert_eq!(shell.taps, cfg.taps);
        let tmax = crate::inkling::PREFILL_TMAX;
        let vocab = 201_024;
        assert_eq!(DsparkScratchPlan::for_config(&shell, tmax, vocab), None);

        // The old shell used one dummy KV head and reserved all four large buffers.
        let synthetic = DraftConfig { layers: 1, ..shell };
        let plan = DsparkScratchPlan::for_config(&synthetic, tmax, vocab).unwrap();
        assert_eq!(plan, DsparkScratchPlan { context_mix: 4_718_592, context_kv: 524_288, activation_rows: 2048, base_logits: 1_407_168 });
        // QAct::with_f16 reserves i8 and f16 values plus one f32 scale per 32 values.
        let activation_values = plan.activation_rows * synthetic.hidden;
        let activation_bytes = 3 * activation_values + 4 * (activation_values / 32);
        assert_eq!(4 * (plan.context_mix + plan.context_kv + plan.base_logits) + activation_bytes, 41_345_792);

        let dspark = DraftConfig { layers: 3, kv_heads: 4, ..synthetic };
        let plan = DsparkScratchPlan::for_config(&dspark, tmax, vocab).unwrap();
        assert_eq!(plan.context_kv, 2_097_152);
        assert_eq!(plan.activation_rows, tmax);
    }

    #[test]
    fn item_words_match_exact_row_count() {
        for rows in 1..=astral_kernels::ops::QITEM_ROWS {
            let w = item_words(rows, 0);
            assert_eq!(w.len(), QItem::WORDS);
            assert_eq!(w[0], 0);
            assert_eq!(w[1], rows as u32);
            for r in 0..rows {
                assert_eq!(w[2 + r], r as u32);
                assert_eq!(w[2 + astral_kernels::ops::QITEM_ROWS + r], r as u32);
            }
        }
    }
}
