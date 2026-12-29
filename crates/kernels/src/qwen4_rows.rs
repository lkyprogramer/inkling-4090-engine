// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! KV-3 (`ASTRAL_Q4_LAZY`): launchers for the kernels of `cu/qwen4.cu` that read or write a conversation's state, in the forms that
//! take a rows table ([`rows_table`]): the rows of one verify may belong to several conversations, and the rows kept of the verify
//! before update the recurrent state at the start of the next one. A state buffer is passed as its offset from the base of a
//! conversation's state ([`StateOff`]), whose layout all conversations share.

use crate::ops::QAct;
use crate::qwen::{GdnShape, GDN_D};
use crate::qwen4::{idx_k16, qsa_first_score, qsa_keep_all, sparse_max_splits, sparse_workspace, IdxScore, Q4_HD, SPARSE_SB, TOPK_SEG_CAP, TOPK_SEG_S};
use crate::{product, KernelRegistry};
use astral_core::{AstralError, Result};
use astral_gpu::{param, Dev, DevMut, DeviceBuffer, DeviceCopy, Function, LaunchConfig, Stream};

/// Rows of one table, and conversations (`KV3_ROWS`, the `SegT` entries after them).
pub const ROWS_MAX: usize = 8;
pub const SEGS_MAX: usize = 4;
/// `ASTRAL_Q4_ATTN_SHARE`: from so many rows on, K and V read once per KV head (1 and 2 rows are 5-7% faster with a block per head).
pub const SHARE_ROWS: u32 = 3;
/// `ASTRAL_Q4_IDX_FUSE`: rows of up to so many blocks are selected as one segment, and the most shared memory a merge may take beside the
/// segment pass's own.
pub const IDX_SOLO: u32 = 2 * TOPK_SEG_S;
const FUSE_SMEM: u32 = 56 << 10;
/// u64 words of a table.
pub const TABLE_WORDS: usize = 2 * ROWS_MAX + 4 * SEGS_MAX;

fn invalid(m: String) -> AstralError {
    AstralError::Invalid(m)
}

fn need(what: &str, have: usize, want: usize) -> Result<()> {
    if have < want {
        return Err(invalid(format!("qwen4 rows {what}: buffer has {have} elements, need {want}")));
    }
    Ok(())
}

/// One conversation's part of a verify: `n` new rows from position `pos`, and the `k` rows from row `k0` of the record of the verify
/// before, whose updates of the recurrent state it still has to make.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Seg {
    /// The device address of its state.
    pub base: u64,
    pub pos: u32,
    pub n: u32,
    pub k0: u32,
    pub k: u32,
}

/// The rows table of `segs` (their new rows one after another, in order): `RowT[8]`, then `SegT[4]` as the kernels read them.
pub fn rows_table(segs: &[Seg]) -> Result<[u64; TABLE_WORDS]> {
    let rows: usize = segs.iter().map(|s| s.n as usize).sum();
    if segs.is_empty() || segs.len() > SEGS_MAX || rows > ROWS_MAX || segs.iter().any(|s| (s.k0 + s.k) as usize > ROWS_MAX) {
        return Err(invalid(format!("qwen4 rows table: {} conversations, {rows} rows", segs.len())));
    }
    let two = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
    let mut t = [0u64; TABLE_WORDS];
    let mut r0 = 0u32;
    for (i, s) in segs.iter().enumerate() {
        for r in 0..s.n {
            let at = 2 * (r0 + r) as usize;
            t[at] = s.base;
            t[at + 1] = two(s.pos + r, i as u32);
        }
        let at = 2 * ROWS_MAX + 4 * i;
        t[at] = s.base;
        t[at + 1] = two(s.pos, r0);
        t[at + 2] = two(s.n, s.k0);
        t[at + 3] = u64::from(s.k);
        r0 += s.n;
    }
    Ok(t)
}

/// A state buffer: its offset from the state's base, and its elements.
#[derive(Debug, Clone, Copy)]
pub struct StateOff {
    off: u64,
    len: usize,
}

impl StateOff {
    pub fn of<T: DeviceCopy>(b: &impl Dev<T>, base: u64) -> Result<Self> {
        let off = b.dptr().checked_sub(base).ok_or_else(|| invalid("a state buffer below its state's base".into()))?;
        Ok(Self { off, len: b.dlen() })
    }
}

/// Launches `$f` with the named parameters in order.
macro_rules! launch {
    ($f:expr, $s:expr, $grid:expr, $block:expr, $smem:expr; $($n:ident = $e:expr),+ $(,)?) => {{
        $(let mut $n = $e;)+
        let mut p = [$(param(&mut $n)),+];
        // SAFETY: every caller lists the parameters of the kernel's C signature in qwen4.cu and checks the buffers' sizes first; the
        // positions in the table are clamped by the kernels.
        unsafe { $f.launch(LaunchConfig { grid: $grid, block: ($block, 1, 1), shared_mem_bytes: $smem }, $s, &mut p) }
    }};
}

/// The shape of the QSA indexer: query heads, head size, positions per block, rotary dimensions.
#[derive(Debug, Clone, Copy)]
pub struct IdxShape {
    pub heads: u32,
    pub dim: u32,
    pub compress: u32,
    pub rotary: u32,
    pub theta: f32,
    pub eps: f32,
    pub capacity: u32,
}

/// The shape of the attention: heads, key / value heads, rotary dimensions.
#[derive(Debug, Clone, Copy)]
pub struct AttnShape {
    pub heads: u32,
    pub kv_heads: u32,
    pub rotary: u32,
    pub theta: f32,
    pub eps: f32,
    pub capacity: u32,
}

/// The FP8 K / V of one layer: rows, then their scales.
#[derive(Debug, Clone, Copy)]
pub struct Kv8 {
    pub kc: StateOff,
    pub vc: StateOff,
    pub ks: StateOff,
    pub vs: StateOff,
}

/// What [`Qwen4Rows::gdn_conv_prep`] reads besides the projections: the conv's weights, the a / b projections (`[rows][a, b]`, vh each) and
/// the constants of the decay.
pub struct GdnPrep<'a, D: Dev<f32>> {
    pub conv: &'a D,
    pub ab: &'a D,
    pub neg_a: &'a D,
    pub dt_bias: &'a D,
}

/// Prepared rows of a GDN visit (`astral_qw_gdn_prep`): qkv, beta, g.
pub struct GdnRows<'a, D: Dev<f32>> {
    pub qkv: &'a D,
    pub beta: &'a D,
    pub g: &'a D,
}

pub struct Qwen4Rows {
    conv_silu: Function,
    conv_state: Function,
    gdn_recur: Function,
    ple_conv: Function,
    ple_conv_state: Function,
    idx_store: Function,
    /// [f32, f16]: what the block keys are kept as (`k16`, [`Qwen4Rows::set_idx_k16`]).
    idx_blocks: [Function; 2],
    k16: bool,
    idx_score: [IdxScore<7>; 2],
    qsa_keep_all: bool,
    topk_seg: Function,
    topk_merge: Function,
    attn_prep8: Function,
    attn_sparse8: Function,
    attn_merge: Function,
    gdn_conv_prep: Function,
    gdn_recur_cs: Function,
    idx_score_sp: [IdxScore<7>; 2],
    topk_fused: Function,
    attn_fused: Function,
    /// `ASTRAL_Q4_ATTN_SHARE=1`: `attn_fused` with the K and V bytes of a split read once for the heads of a KV head.
    attn_share: Function,
    share: bool,
    /// `ASTRAL_Q4_IDX_FUSE`: a counter per row (0 between launches), and the blocks of a row selected as one segment.
    idx_fuse: Option<(DeviceBuffer<u32>, u32)>,
}

impl Qwen4Rows {
    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        let f = |n: &str| reg.function("qwen4", n);
        let topk_merge = f("astral_q4_idx_topk_merge_l")?;
        topk_merge.set_max_dynamic_shared(TOPK_SEG_CAP * 8)?;
        let topk_fused = f("astral_q4_idx_topk_fused_l")?;
        topk_fused.set_max_dynamic_shared(FUSE_SMEM)?;
        Ok(Self {
            conv_silu: f("astral_q4_conv_silu_l")?,
            conv_state: f("astral_q4_conv_state_l")?,
            gdn_recur: f("astral_q4_gdn_recur_l")?,
            ple_conv: f("astral_q4_ple_conv_l")?,
            ple_conv_state: f("astral_q4_ple_conv_state_l")?,
            idx_store: f("astral_q4_idx_store_l")?,
            idx_blocks: [f("astral_q4_idx_blocks_l")?, f("astral_q4_idx_blocks_l_h")?],
            k16: idx_k16()?,
            idx_score: [IdxScore::new(reg, "astral_q4_idx_score_rt_l")?, IdxScore::new(reg, "astral_q4_idx_score_rt_l_h")?],
            qsa_keep_all: qsa_keep_all()?,
            topk_seg: f("astral_q4_idx_topk_seg_l")?,
            topk_merge,
            attn_prep8: f("astral_q4_attn_prep8_l")?,
            attn_sparse8: f("astral_q4_attn_sparse8_l")?,
            attn_merge: f("astral_q4_attn_sparse_merge_l")?,
            gdn_conv_prep: f("astral_q4_gdn_conv_prep_l")?,
            gdn_recur_cs: f("astral_q4_gdn_recur_cs_l")?,
            idx_score_sp: [IdxScore::new(reg, "astral_q4_idx_score_sp_l")?, IdxScore::new(reg, "astral_q4_idx_score_sp_l_h")?],
            topk_fused,
            attn_fused: f("astral_q4_attn_sparse8_fused_l")?,
            attn_share: f("astral_q4_attn_sparse8_share_l")?,
            share: false,
            idx_fuse: None,
        })
    }

    /// `ASTRAL_Q4_QSA_KEEP_ALL=1`: skip unneeded scores independently for each conversation in the device table.
    pub fn set_qsa_keep_all(&mut self, on: bool) {
        self.qsa_keep_all = on;
    }

    /// `ASTRAL_Q4_IDX_K16=1`: as [`crate::qwen4::Qwen4Ops::set_idx_k16`].
    pub fn set_idx_k16(&mut self, on: bool) {
        self.k16 = on;
    }

    fn key_len(&self, dim: u32) -> u32 {
        if self.k16 {
            dim / 2
        } else {
            dim
        }
    }

    /// `ASTRAL_Q4_ATTN_SHARE=1`: a fused [`Qwen4Rows::attn_sparse8`] of 8 heads per KV head and 4 positions per block reads K and V once
    /// per KV head (the same bits); other shapes, and fewer than [`SHARE_ROWS`] rows, keep the block per head.
    pub fn set_attn_share(&mut self, on: bool) {
        self.share = on;
    }

    /// `ASTRAL_Q4_IDX_FUSE=1`: [`Qwen4Rows::idx_select`] scores with the whole grid and selects in one launch (the same output): a counter
    /// per row (zeroed), and the blocks of a row to select as one segment ([`IDX_SOLO`]). None: the three launches.
    pub fn set_idx_fuse(&mut self, f: Option<(DeviceBuffer<u32>, u32)>) -> Result<()> {
        if let Some((c, solo)) = &f {
            need("idx fuse counters", c.len(), ROWS_MAX)?;
            need("idx fuse segment", *solo as usize, TOPK_SEG_S as usize)?;
        }
        self.idx_fuse = f;
        Ok(())
    }

    /// `ASTRAL_Q4_GDN_FUSE=1`: [`Qwen4Rows::conv_silu`] and `astral_qw_gdn_prep` of its output in one launch, the same bits. The conv state
    /// after the kept rows is left to [`Qwen4Rows::gdn_recur`].
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv_prep<D: Dev<f32>>(
        &self,
        s: &Stream,
        sh: GdnShape,
        src: &impl Dev<f32>,
        prev: &impl Dev<f32>,
        stride: usize,
        x: &GdnPrep<'_, D>,
        out: (&mut impl DevMut<f32>, &mut impl DevMut<f32>, &mut impl DevMut<f32>),
        tab: &impl Dev<u64>,
        state: StateOff,
        rows: u32,
    ) -> Result<()> {
        let (kh, vh, n) = (sh.k_heads, sh.v_heads, rows as usize);
        let (v, c) = (vh as usize, sh.qkv_width() as usize);
        if n == 0 || n > ROWS_MAX || sh.head_dim != GDN_D || vh > GDN_D || stride < c {
            return Err(invalid(format!("qwen4 rows gdn conv: {n} rows of {kh} / {vh} heads of {}, stride {stride}", sh.head_dim)));
        }
        need("gdn conv src", src.dlen(), (n - 1) * stride + c)?;
        need("gdn conv kept rows", prev.dlen(), ROWS_MAX * stride)?;
        need("gdn conv weight", x.conv.dlen(), 4 * c)?;
        need("gdn conv state", state.len, 3 * c)?;
        need("gdn ab", x.ab.dlen(), n * 2 * v)?;
        need("gdn constants", x.neg_a.dlen().min(x.dt_bias.dlen()), v)?;
        need("gdn qkv", out.0.dlen(), n * c)?;
        need("gdn beta", out.1.dlen().min(out.2.dlen()), n * v)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        launch!(self.gdn_conv_prep, s, (2 * kh + vh, rows, 1), GDN_D, 0;
            a = src.dptr(), p = prev.dptr(), st = stride as u32, q = out.0.dptr(), t = tab.dptr(), o = state.off, w = x.conv.dptr(), pb = x.ab.dptr() + u64::from(vh) * 4, pa = x.ab.dptr(),
            abs = 2 * vh, na = x.neg_a.dptr(), dt = x.dt_bias.dptr(), be = out.1.dptr(), g = out.2.dptr(), k = kh, h = vh)
    }

    /// The causal 4-tap conv + SiLU of the new rows of `src` (after the kept rows of `prev`, after the state) into `dst`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_silu(
        &self,
        s: &Stream,
        src: &impl Dev<f32>,
        prev: &impl Dev<f32>,
        stride: usize,
        dst: &mut impl DevMut<f32>,
        tab: &impl Dev<u64>,
        state: StateOff,
        w: &impl Dev<f32>,
        channels: u32,
        rows: u32,
    ) -> Result<()> {
        let (c, n) = (channels as usize, rows as usize);
        if n == 0 || n > ROWS_MAX || stride < c {
            return Err(invalid(format!("qwen4 rows conv: {n} rows of {channels}, stride {stride}")));
        }
        need("conv src", src.dlen(), (n - 1) * stride + c)?;
        need("conv kept rows", prev.dlen(), ROWS_MAX * stride)?;
        need("conv dst", dst.dlen(), n * c)?;
        need("conv state", state.len, 3 * c)?;
        need("conv weight", w.dlen(), 4 * c)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        launch!(self.conv_silu, s, (channels.div_ceil(128), rows, 1), 128, 0;
            a = src.dptr(), b = prev.dptr(), st = stride as u32, d = dst.dptr(), t = tab.dptr(), o = state.off, ww = w.dptr(), ch = channels)
    }

    /// The conv state after the kept rows of `prev`, for each of `segs` conversations.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_state(&self, s: &Stream, prev: &impl Dev<f32>, stride: usize, tab: &impl Dev<u64>, state: StateOff, channels: u32, segs: u32) -> Result<()> {
        need("conv kept rows", prev.dlen(), ROWS_MAX * stride)?;
        need("conv state", state.len, 3 * channels as usize)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        launch!(self.conv_state, s, (channels.div_ceil(128), segs, 1), 128, 0; b = prev.dptr(), st = stride as u32, t = tab.dptr(), o = state.off, ch = channels)
    }

    /// The delta rule over the kept rows of `prev` (the state is stored after them), then over the new rows of `cur` into `out`. With `conv`
    /// (the kept rows' projections, their stride, the conv state) also what [`Qwen4Rows::conv_state`] does.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recur<D: Dev<f32>>(
        &self,
        s: &Stream,
        cur: &GdnRows<'_, D>,
        prev: &GdnRows<'_, D>,
        stride: usize,
        tab: &impl Dev<u64>,
        state: StateOff,
        out: &mut impl DevMut<f32>,
        kh: u32,
        vh: u32,
        rows: u32,
        segs: u32,
        conv: Option<(&DeviceBuffer<f32>, usize, StateOff)>,
    ) -> Result<()> {
        let (v, d) = (vh as usize, crate::qwen::GDN_D as usize);
        if kh == 0 || !vh.is_multiple_of(kh) || stride < (2 * kh + vh) as usize * d || rows as usize > ROWS_MAX {
            return Err(invalid(format!("qwen4 rows gdn: heads {kh} / {vh}, stride {stride}, {rows} rows")));
        }
        for r in [cur, prev] {
            need("gdn qkv", r.qkv.dlen(), ROWS_MAX * stride)?;
            need("gdn beta", r.beta.dlen(), ROWS_MAX * v)?;
            need("gdn g", r.g.dlen(), ROWS_MAX * v)?;
        }
        need("gdn state", state.len, v * d * d)?;
        need("gdn out", out.dlen(), rows as usize * v * d)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        if let Some((raw, raw_stride, tail)) = conv {
            let c = (2 * kh + vh) as usize * d;
            need("gdn conv row", raw_stride, c)?;
            need("gdn conv kept rows", raw.len(), ROWS_MAX * raw_stride)?;
            need("gdn conv state", tail.len, 3 * c)?;
            return launch!(self.gdn_recur_cs, s, (vh, GDN_D / 32, segs), 128, 0;
                q = cur.qkv.dptr(), b = cur.beta.dptr(), g = cur.g.dptr(), qp = prev.qkv.dptr(), bp = prev.beta.dptr(), gp = prev.g.dptr(),
                st = stride as u32, t = tab.dptr(), o = state.off, po = out.dptr(), k = kh, h = vh, r = raw.dptr(), rs = raw_stride as u32, co = tail.off);
        }
        launch!(self.gdn_recur, s, (vh, crate::qwen::GDN_D / 32, segs), 128, 0;
            q = cur.qkv.dptr(), b = cur.beta.dptr(), g = cur.g.dptr(), qp = prev.qkv.dptr(), bp = prev.beta.dptr(), gp = prev.g.dptr(),
            st = stride as u32, t = tab.dptr(), o = state.off, po = out.dptr(), k = kh, h = vh)
    }

    /// The PLE's dilated conv + SiLU of the new rows of `line` added to `out`, then the state after the kept rows of `prev`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv(
        &self,
        s: &Stream,
        out: &mut impl DevMut<f32>,
        line: &impl Dev<f32>,
        prev: &impl Dev<f32>,
        tab: &impl Dev<u64>,
        state: StateOff,
        w: &impl Dev<f32>,
        channels: u32,
        kernel: u32,
        dilation: u32,
        rows: u32,
        segs: u32,
    ) -> Result<()> {
        let (c, n) = (channels as usize, rows as usize);
        if kernel == 0 || dilation == 0 || n == 0 || n > ROWS_MAX {
            return Err(invalid(format!("qwen4 rows ple_conv: kernel {kernel} dilation {dilation} rows {rows}")));
        }
        let hist = (kernel - 1) * dilation;
        need("ple out", out.dlen(), n * c)?;
        need("ple line", line.dlen(), n * c)?;
        need("ple weight", w.dlen(), c * kernel as usize)?;
        launch!(self.ple_conv, s, (channels.div_ceil(256), rows, 1), 256, 0;
            a = out.dptr(), l = line.dptr(), b = prev.dptr(), t = tab.dptr(), o = state.off, ww = w.dptr(), ch = channels, k = kernel, d = dilation, hi = hist)?;
        self.ple_conv_state(s, prev, tab, state, channels, hist, segs)
    }

    /// The PLE conv's state (`hist` rows) after the kept rows of `prev`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv_state(&self, s: &Stream, prev: &impl Dev<f32>, tab: &impl Dev<u64>, state: StateOff, channels: u32, hist: u32, segs: u32) -> Result<()> {
        need("ple kept rows", prev.dlen(), ROWS_MAX * channels as usize)?;
        need("ple state", state.len, hist as usize * channels as usize)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        launch!(self.ple_conv_state, s, (channels.div_ceil(256), segs, 1), 256, 0; b = prev.dptr(), t = tab.dptr(), o = state.off, ch = channels, hi = hist)
    }

    /// [`crate::qwen4::Qwen4Ops::idx_prep`] with a rows table.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_prep(
        &self,
        s: &Stream,
        qk: &impl Dev<f32>,
        stride: usize,
        off: usize,
        qn: &impl Dev<f32>,
        kn: &impl Dev<f32>,
        qi: &mut impl DevMut<f32>,
        raw: StateOff,
        bkeys: StateOff,
        tab: &impl Dev<u64>,
        x: IdxShape,
        rows: u32,
        segs: u32,
    ) -> Result<()> {
        let (n, w, dim) = (rows as usize, ((x.heads + 1) * x.dim) as usize, x.dim as usize);
        if n == 0 || n > ROWS_MAX || x.heads == 0 || x.compress == 0 || x.dim > 256 || !x.dim.is_multiple_of(32) || x.rotary > x.dim || !x.rotary.is_multiple_of(2) || stride < off + w {
            return Err(invalid(format!("qwen4 rows idx_prep: {x:?} stride {stride} off {off}")));
        }
        need("idx qk", qk.dlen(), (n - 1) * stride + off + w)?;
        need("idx q norm", qn.dlen(), dim)?;
        need("idx k norm", kn.dlen(), dim)?;
        need("idx qi", qi.dlen(), n * product(&[x.heads, x.dim]))?;
        let ring = u32::try_from(raw.len / dim).map_err(|_| invalid("idx ring".into()))?;
        need("idx raw keys", ring as usize, x.capacity.min(ROWS_MAX as u32 + x.compress - 1) as usize)?;
        need("idx block keys", bkeys.len, product(&[x.capacity / x.compress, self.key_len(x.dim)]))?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        launch!(self.idx_store, s, (x.heads + 1, rows, 1), x.dim, 0;
            a = qk.dptr(), rs = stride as u32, of = off as u32, q = qn.dptr(), i = qi.dptr(), r = raw.off, t = tab.dptr(), h = x.heads, d = x.dim, ro = x.rotary, th = x.theta, e = x.eps, cap = x.capacity, rg = ring)?;
        launch!(self.idx_blocks[usize::from(self.k16)], s, (rows / x.compress + 1, segs, 1), x.dim, 0;
            r = raw.off, b = bkeys.off, k = kn.dptr(), t = tab.dptr(), n = rows, c = x.compress, d = x.dim, ro = x.rotary, th = x.theta, e = x.eps, rg = ring)
    }

    /// Whether [`Qwen4Rows::idx_select`] takes an indexer of this shape keeping `k` blocks.
    pub fn idx_ok(x: IdxShape, k: u32) -> bool {
        let segs = (x.capacity / x.compress.max(1)).div_ceil(TOPK_SEG_S);
        x.dim == 128 && matches!(x.heads, 1 | 2 | 4) && (1..=32).contains(&segs) && segs * k <= TOPK_SEG_CAP
    }

    /// Rows of `kept` (`k` each) [`Qwen4Rows::idx_select`] needs for `rows` rows: the result, then the segments' candidates and counts.
    pub fn kept_rows(x: IdxShape, k: u32, rows: u32) -> usize {
        let segs = (x.capacity / x.compress).div_ceil(TOPK_SEG_S);
        (rows + (rows * segs * k + rows * segs).div_ceil(k)) as usize
    }

    /// [`crate::qwen4::Qwen4Ops::idx_select`] with a rows table, in one group: each conversation's rows against its own block keys, then
    /// the kept blocks of every row in segments. With `set_qsa_keep_all(true)`, only scores needed for selection are written.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_select(
        &self,
        s: &Stream,
        qi: &impl Dev<f32>,
        bkeys: StateOff,
        scores: &mut impl DevMut<f32>,
        kept: &mut impl DevMut<i32>,
        nkept: &mut impl DevMut<i32>,
        tab: &impl Dev<u64>,
        x: IdxShape,
        k: u32,
        rows: u32,
        segs: u32,
    ) -> Result<()> {
        let n = rows as usize;
        if n == 0 || n > ROWS_MAX || k == 0 || !Self::idx_ok(x, k) {
            return Err(invalid(format!("qwen4 rows idx_select: {x:?} k {k} rows {rows}")));
        }
        let nb = x.capacity / x.compress;
        need("idx qi", qi.dlen(), n * product(&[x.heads, x.dim]))?;
        need("idx block keys", bkeys.len, product(&[nb, self.key_len(x.dim)]))?;
        need("idx scores", scores.dlen(), n * nb as usize)?;
        need("idx kept", kept.dlen(), Self::kept_rows(x, k, rows) * k as usize)?;
        need("idx nkept", nkept.dlen(), n)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        let score = &(if self.idx_fuse.is_some() { &self.idx_score_sp } else { &self.idx_score })[usize::from(self.k16)];
        let cutoff = if self.qsa_keep_all { qsa_first_score(k, x.compress) } else { 0 };
        let cfg = LaunchConfig { grid: (nb.div_ceil(64), segs, 1), block: (256, 1, 1), shared_mem_bytes: ROWS_MAX as u32 * 4 * x.heads * x.dim };
        score.launch(s, cfg, [qi.dptr(), bkeys.off, scores.dptr(), tab.dptr()], [x.heads, x.dim, x.compress, nb, 0, rows, ROWS_MAX as u32], cutoff)?;
        let parts = nb.div_ceil(TOPK_SEG_S);
        let wi = kept.dptr() + u64::from(rows * k) * 4;
        let wn = wi + u64::from(rows * parts * k) * 4;
        if let Some((cnt, solo)) = &self.idx_fuse {
            if parts * k * 8 > FUSE_SMEM || k > *solo {
                return Err(invalid(format!("qwen4 rows idx_select in one launch: {parts} segments, k {k}")));
            }
            return launch!(self.topk_fused, s, (parts, rows, 1), 1024, parts * k * 8;
                sc = scores.dptr(), m = nb, i = wi, c = wn, ke = kept.dptr(), nk = nkept.dptr(), ct = cnt.dptr(), t = tab.dptr(), cc = x.compress, kk = k, ss = TOPK_SEG_S, np = parts, so = *solo);
        }
        launch!(self.topk_seg, s, (parts, rows, 1), 1024, 0;
            sc = scores.dptr(), m = nb, i = wi, c = wn, t = tab.dptr(), cc = x.compress, kk = k, t0 = 0u32, ss = TOPK_SEG_S, np = parts)?;
        launch!(self.topk_merge, s, (rows, 1, 1), 1024, parts * k * 8;
            sc = scores.dptr(), m = nb, i = wi, c = wn, ke = kept.dptr(), nk = nkept.dptr(), t = tab.dptr(), cc = x.compress, kk = k, t0 = 0u32, ss = TOPK_SEG_S, np = parts)
    }

    /// [`crate::qwen4::Qwen4Ops::attn_prep8`] with a rows table.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep8(
        &self,
        s: &Stream,
        qkv: &impl Dev<f32>,
        stride: usize,
        qn: &impl Dev<f32>,
        kn: &impl Dev<f32>,
        q_out: &mut impl DevMut<f32>,
        gate_out: &mut impl DevMut<f32>,
        kv: Kv8,
        tab: &impl Dev<u64>,
        a: AttnShape,
        rows: u32,
    ) -> Result<()> {
        let (n, hd) = (rows as usize, Q4_HD);
        let width = ((2 * a.heads + 2 * a.kv_heads) * hd) as usize;
        if a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) || a.rotary > hd || !a.rotary.is_multiple_of(2) || n == 0 || n > ROWS_MAX || stride < width {
            return Err(invalid(format!("qwen4 rows attn_prep8: {a:?} stride {stride} rows {rows}")));
        }
        need("attn qkv", qkv.dlen(), (n - 1) * stride + width)?;
        need("attn q norm", qn.dlen(), hd as usize)?;
        need("attn k norm", kn.dlen(), hd as usize)?;
        need("attn q out", q_out.dlen(), n * product(&[a.heads, hd]))?;
        need("attn gate out", gate_out.dlen(), n * product(&[a.heads, hd]))?;
        Self::kv_need(kv, a)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        let kp = qkv.dptr() + u64::from(2 * a.heads * hd) * 4;
        launch!(self.attn_prep8, s, (a.heads + 2 * a.kv_heads, rows, 1), hd, 0;
            q = qkv.dptr(), k = kp, v = kp + u64::from(a.kv_heads * hd) * 4, rs = stride as u32, n1 = qn.dptr(), n2 = kn.dptr(), qo = q_out.dptr(), g = gate_out.dptr(),
            kc = kv.kc.off, vc = kv.vc.off, ks = kv.ks.off, vs = kv.vs.off, t = tab.dptr(), h = a.heads, kh = a.kv_heads, d = hd, ro = a.rotary, th = a.theta, e = a.eps, cap = a.capacity)
    }

    fn kv_need(kv: Kv8, a: AttnShape) -> Result<()> {
        let rows = (a.capacity * a.kv_heads) as usize;
        need("k cache", kv.kc.len, rows * Q4_HD as usize)?;
        need("v cache", kv.vc.len, rows * Q4_HD as usize)?;
        need("k scales", kv.ks.len, rows)?;
        need("v scales", kv.vs.len, rows)
    }

    /// [`crate::qwen4::Qwen4Ops::attn_sparse8`] with a rows table. `fuse` (`ASTRAL_Q4_ATTN_FUSE=1`: the rows' gates, a counter per head and row,
    /// 0 between launches): the splits, their merge and `x *= sigmoid(gate)` in one launch, the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse8(
        &self,
        s: &Stream,
        q: &impl Dev<f32>,
        kv: Kv8,
        work: &mut impl DevMut<f32>,
        out: &mut impl DevMut<f32>,
        kept: &impl Dev<i32>,
        nkept: &impl Dev<i32>,
        k: u32,
        tab: &impl Dev<u64>,
        a: AttnShape,
        compress: u32,
        rows: u32,
        fuse: Option<(&DeviceBuffer<f32>, &DeviceBuffer<u32>)>,
    ) -> Result<()> {
        let n = rows as usize;
        if a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) || compress == 0 || n == 0 || n > ROWS_MAX {
            return Err(invalid(format!("qwen4 rows attn_sparse8: {a:?} c {compress} rows {rows}")));
        }
        let max_splits = sparse_max_splits(k);
        need("sparse q", q.dlen(), n * product(&[a.heads, Q4_HD]))?;
        Self::kv_need(kv, a)?;
        need("sparse workspace", work.dlen(), sparse_workspace(rows, a.heads, max_splits))?;
        need("sparse out", out.dlen(), n * product(&[a.heads, Q4_HD]))?;
        need("sparse kept", kept.dlen(), n * k as usize)?;
        need("sparse nkept", nkept.dlen(), n)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        if let Some((gate, cnt)) = fuse {
            need("sparse gates", gate.dlen(), n * product(&[a.heads, Q4_HD]))?;
            need("sparse counters", cnt.len(), n * a.heads as usize)?;
            if max_splits > 64 {
                return Err(invalid(format!("qwen4 rows attention in one launch: {max_splits} splits")));
            }
            let share = self.share && rows >= SHARE_ROWS && a.heads == 8 * a.kv_heads && compress == 4 && k.is_multiple_of(SPARSE_SB);
            let (f, across, threads) = if share { (&self.attn_share, a.kv_heads, 256) } else { (&self.attn_fused, a.heads, 128) };
            return launch!(f, s, (across, max_splits, rows), threads, 0;
                pq = q.dptr(), kc = kv.kc.off, vc = kv.vc.off, ks = kv.ks.off, vs = kv.vs.off, w = work.dptr(), ke = kept.dptr(), nk = nkept.dptr(), kk = k, t = tab.dptr(),
                h = a.heads, kh = a.kv_heads, sc = 1.0f32 / (Q4_HD as f32).sqrt(), c = compress, cap = a.capacity, ms = max_splits, o = out.dptr(), g = gate.dptr(), ct = cnt.dptr());
        }
        launch!(self.attn_sparse8, s, (a.heads, max_splits, rows), 128, 0;
            pq = q.dptr(), kc = kv.kc.off, vc = kv.vc.off, ks = kv.ks.off, vs = kv.vs.off, w = work.dptr(), ke = kept.dptr(), nk = nkept.dptr(), kk = k, t = tab.dptr(),
            h = a.heads, kh = a.kv_heads, sc = 1.0f32 / (Q4_HD as f32).sqrt(), c = compress, cap = a.capacity, ms = max_splits)?;
        launch!(self.attn_merge, s, (a.heads, rows, 1), 256, 0; w = work.dptr(), o = out.dptr(), nk = nkept.dptr(), t = tab.dptr(), c = compress, cap = a.capacity, ms = max_splits)
    }
}

/// One row of a proposal, or of the context rows written before it: the state of its conversation (0: no such row), its position, and the
/// row of the block at which its conversation's part begins.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DraftRow {
    pub base: u64,
    pub pos: u32,
    pub first: u32,
}

/// u64 words of a [`draft_table`]: ROWS_MAX rows of the block, as many of the context, then how each row of the block is drawn.
pub const DRAFT_WORDS: usize = 5 * ROWS_MAX;
/// 32-bit words [`DraftRows::select`] writes per draft: the token, the best candidate's chance, the candidates' scores and their ids.
pub const DRAWN_WORDS: usize = 2 + 2 * crate::dspark::DF2_TOPK as usize;

pub fn draft_table(block: &[DraftRow], feed: &[DraftRow], draws: &[(f32, f32)]) -> Result<[u64; DRAFT_WORDS]> {
    if block.len() > ROWS_MAX || draws.len() > ROWS_MAX || feed.len() > ROWS_MAX || block.iter().enumerate().any(|(i, r)| r.first as usize > i) {
        return Err(invalid(format!("draft table: {} rows after {} of context", block.len(), feed.len())));
    }
    let mut t = [0u64; DRAFT_WORDS];
    for (at, r) in block.iter().enumerate().chain(feed.iter().enumerate().map(|(i, r)| (ROWS_MAX + i, r))) {
        t[2 * at] = r.base;
        t[2 * at + 1] = u64::from(r.pos) | (u64::from(r.first) << 32);
    }
    for (w, d) in t[4 * ROWS_MAX..].iter_mut().zip(draws) {
        *w = u64::from(d.0.to_bits()) | (u64::from(d.1.to_bits()) << 32);
    }
    Ok(t)
}

/// KV-3 (`ASTRAL_Q4_LAZY_DRAFT`): the draft's kernels that read a position or the context ring, with a [`draft_table`] on the device: one
/// proposal holds the rows of several conversations, each with its own ring (given by its offset in the state).
pub struct DraftRows {
    head_prep: Function,
    conv: Function,
    select: Function,
    attn_part: Function,
    attn_merge: Function,
    /// `ASTRAL_Q4_DRAFT_ATTN_TC=1`: the keys once for all rows and heads, on tensor cores.
    attn_tc: [Function; 2],
    tc: bool,
    /// `ASTRAL_Q4_DRAFT_FUSE=1`: a convolution with the residual and the norm after it, and a layer's head preparations, in one launch each.
    conv_rms: Function,
    head_prep3: Function,
    topk: [Function; 2],
    fused: bool,
}

/// Where [`DraftRows::head_prep`] writes: rows of a buffer, or the rows' positions in a ring of so many rows.
pub enum PrepTo {
    Rows(u64),
    Ring(StateOff, u32),
}

/// The draft's attention: heads, key / value heads, window, rows of the ring.
#[derive(Debug, Clone, Copy)]
pub struct DraftShape {
    pub heads: u32,
    pub kv_heads: u32,
    pub window: u32,
    pub ring: u32,
}

impl DraftRows {
    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        let f = |n: &str| reg.function("dspark", n);
        Ok(Self {
            head_prep: f("astral_dsp_head_prep_l")?,
            conv: f("astral_df2_conv_l")?,
            select: f("astral_df2_select_l")?,
            attn_part: reg.function("qwen4", "astral_q4d_attn_part_l")?,
            attn_merge: reg.function("qwen4", "astral_q4d_attn_merge")?,
            attn_tc: [reg.function("qwen4", "astral_q4d_attn_tc_l")?, reg.function("qwen4", "astral_q4d_attn_tc_merge")?],
            tc: false,
            conv_rms: f("astral_df2_conv_rms_l")?,
            head_prep3: f("astral_dsp_head_prep3_l")?,
            topk: [f("astral_df2_topk_part_s")?, f("astral_df2_topk_fin_s")?],
            fused: false,
        })
    }

    /// `ASTRAL_Q4_DRAFT_ATTN_TC=1`: [`DraftRows::attn`] of a whole block of rows on tensor cores (f16 queries, keys, values and weights; the
    /// same values but for rounding). Its partials then take [`DraftRows::part_len`].
    pub fn set_tc(&mut self, on: bool) {
        self.tc = on;
    }

    /// `ASTRAL_Q4_DRAFT_FUSE=1`: proposals take [`DraftRows::conv_rms`], [`DraftRows::head_prep3`] and [`DraftRows::topk`] (bit for bit).
    pub fn set_fuse(&mut self, on: bool) {
        self.fused = on;
    }

    pub fn fuse(&self) -> bool {
        self.fused
    }

    /// Blocks of 64 keys that cover the windows of ROWS_MAX rows in a row.
    fn key_blocks(window: u32) -> u32 {
        (window + ROWS_MAX as u32 - 1).div_ceil(64)
    }

    /// Floats of [`DraftRows::attn`]'s partials.
    pub fn part_len(&self, rows: u32, a: DraftShape) -> usize {
        match self.tc {
            true => ROWS_MAX * (a.heads * Self::key_blocks(a.window)) as usize * (4 + 128),
            false => crate::qwen4::Qwen4Ops::draft_attn_part_len(rows, a.heads),
        }
    }

    fn part(tab: &impl Dev<u64>, feed: bool) -> Result<u64> {
        need("draft table", tab.dlen(), DRAFT_WORDS)?;
        Ok(tab.dptr() + if feed { 16 * ROWS_MAX as u64 } else { 0 })
    }

    /// [`crate::dspark::DsparkOps::head_prep`] with the table's positions (`feed`: of its context rows); `src` holds at least `rows` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn head_prep(
        &self,
        s: &Stream,
        src: u64,
        stride: u32,
        to: PrepTo,
        w: Option<&DeviceBuffer<f32>>,
        rope: bool,
        tab: &impl Dev<u64>,
        feed: bool,
        rows: u32,
        heads: u32,
        theta: f32,
        eps: f32,
    ) -> Result<()> {
        const HD: u32 = crate::dspark::HEAD_DIM;
        if rows == 0 || rows as usize > ROWS_MAX || heads == 0 || heads * HD > stride {
            return Err(invalid(format!("draft head_prep: {rows} rows x {heads} heads, stride {stride}")));
        }
        if let Some(w) = w {
            need("draft head_prep w", w.dlen(), HD as usize)?;
        }
        let (dst, ds, ring) = match to {
            PrepTo::Rows(p) => (p, stride, 0),
            PrepTo::Ring(o, ring) => {
                need("draft ring", o.len, product(&[ring, heads, HD]))?;
                (o.off, heads * HD, ring)
            }
        };
        launch!(self.head_prep, s, (rows, heads, 1), 64, 0;
            p = src, st = stride, d = dst, dd = ds, ww = w.map_or(0, |w| w.dptr()), r = u32::from(rope), t = Self::part(tab, feed)?, c = u32::from(ring > 0), n = ring, th = theta, e = eps)
    }

    /// [`crate::dspark::DsparkOps::df2_conv`] with every conversation's first row the first.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &self,
        s: &Stream,
        x: &DeviceBuffer<f32>,
        dynamic: &DeviceBuffer<f32>,
        base: &DeviceBuffer<f32>,
        side: u32,
        out: Option<&mut DeviceBuffer<f32>>,
        qa: Option<&mut QAct>,
        rows: u32,
        dim: u32,
        tab: &impl Dev<u64>,
    ) -> Result<()> {
        if rows == 0 || rows as usize > ROWS_MAX || !dim.is_multiple_of(32) || side > 1 {
            return Err(invalid(format!("draft conv: {rows} rows of {dim}, side {side}")));
        }
        let n = (rows * dim) as usize;
        need("draft conv x", x.dlen(), n)?;
        need("draft conv dyn", dynamic.dlen(), n / 4)?;
        need("draft conv base", base.dlen(), 4 * dim as usize)?;
        if let Some(o) = &out {
            need("draft conv out", o.dlen(), n)?;
        }
        let (pq, pd, ph) = qa.map_or(Ok((0, 0, 0)), |q| q.planes_for(rows))?;
        launch!(self.conv, s, (rows, 1, 1), (dim / 4).next_multiple_of(32).clamp(64, 1024), 0;
            px = x.dptr(), py = dynamic.dptr(), pb = base.dptr(), sd = side, po = out.map_or(0, |o| o.dptr()), a = pq, b = pd, c = ph, d = dim, t = Self::part(tab, false)?)
    }

    /// [`DraftRows::conv`] of side 1 and the add_rms_q8 after it, bit for bit: `res` += the convolution of `x`, `y` = its norm times `w`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_rms(
        &self,
        s: &Stream,
        x: &DeviceBuffer<f32>,
        dynamic: &DeviceBuffer<f32>,
        base: &DeviceBuffer<f32>,
        res: &mut DeviceBuffer<f32>,
        w: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
        rows: u32,
        dim: u32,
        tab: &impl Dev<u64>,
        eps: f32,
    ) -> Result<()> {
        // Four values a thread, as many threads as the two launches have.
        if rows == 0 || rows as usize > ROWS_MAX || !dim.is_multiple_of(128) || !(256..=4096).contains(&dim) {
            return Err(invalid(format!("draft conv_rms: {rows} rows of {dim}")));
        }
        let n = (rows * dim) as usize;
        need("draft conv_rms x", x.dlen().min(res.dlen()).min(y.dlen()), n)?;
        need("draft conv_rms dyn", dynamic.dlen(), n / 4)?;
        need("draft conv_rms base", base.dlen(), 4 * dim as usize)?;
        need("draft conv_rms w", w.dlen(), dim as usize)?;
        launch!(self.conv_rms, s, (rows, 1, 1), dim / 4, 0;
            px = x.dptr(), py = dynamic.dptr(), pb = base.dptr(), pr = res.dptr(), pw = w.dptr(), po = y.dptr(), d = dim, t = Self::part(tab, false)?, e = eps)
    }

    /// The most values a row [`DraftRows::topk`] takes (chunks of `DF2_CHUNK_S`).
    pub const TOPK_MAX: u32 = 1024 * crate::dspark::DF2_PARTS;

    /// [`crate::dspark::DsparkOps::df2_topk`] without a synchronisation per rank, the same results.
    #[allow(clippy::too_many_arguments)]
    pub fn topk(
        &self,
        s: &Stream,
        x: &DeviceBuffer<f32>,
        stride: u32,
        n: u32,
        rows: u32,
        (pv, pi): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<u32>),
        (cv, ci): (&mut DeviceBuffer<f32>, &mut DeviceBuffer<i32>),
    ) -> Result<()> {
        use crate::dspark::{DF2_PARTS, DF2_TOPK};
        if rows == 0 || !(DF2_TOPK..=Self::TOPK_MAX).contains(&n) {
            return Err(invalid(format!("draft topk: {rows} rows of {n}")));
        }
        need("draft topk x", x.dlen(), (rows as usize - 1) * stride as usize + n as usize)?;
        need("draft topk parts", pv.dlen().min(pi.dlen()), product(&[rows, DF2_PARTS, DF2_TOPK]))?;
        need("draft topk cand", cv.dlen().min(ci.dlen()), product(&[rows, DF2_TOPK]))?;
        launch!(self.topk[0], s, (DF2_PARTS, rows, 1), 256, 0; px = x.dptr(), xs = stride, nn = n, a = pv.dptr(), b = pi.dptr())?;
        launch!(self.topk[1], s, (rows, 1, 1), 256, 0; a = pv.dptr(), b = pi.dptr(), c = cv.dptr(), d = ci.dptr())
    }

    /// A layer's [`DraftRows::head_prep`] launches in one, bit for bit: `src` holds rows of `heads` queries (`feed`: 0 of them), the keys and the
    /// values of `stride` floats; the queries stay in place, the keys and values go to the rings.
    #[allow(clippy::too_many_arguments)]
    pub fn head_prep3(
        &self,
        s: &Stream,
        src: u64,
        stride: u32,
        (kc, vc): (StateOff, StateOff),
        (qw, kw): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
        tab: &impl Dev<u64>,
        feed: bool,
        rows: u32,
        a: DraftShape,
        theta: f32,
        eps: f32,
    ) -> Result<()> {
        const HD: u32 = crate::dspark::HEAD_DIM;
        let heads = if feed { 0 } else { a.heads };
        if rows == 0 || rows as usize > ROWS_MAX || a.kv_heads == 0 || (heads + 2 * a.kv_heads) * HD > stride {
            return Err(invalid(format!("draft head_prep3: {rows} rows, {a:?}, stride {stride}")));
        }
        need("draft head_prep3 w", qw.dlen().min(kw.dlen()), HD as usize)?;
        need("draft ring", kc.len.min(vc.len), product(&[a.ring, a.kv_heads, HD]))?;
        launch!(self.head_prep3, s, (rows, heads + 2 * a.kv_heads, 1), 64, 0;
            p = src, st = stride, k = kc.off, v = vc.off, w0 = qw.dptr(), w1 = kw.dptr(), t = Self::part(tab, feed)?, h = heads, kh = a.kv_heads, n = a.ring, th = theta, e = eps)
    }

    /// [`crate::qwen4::Qwen4Ops::draft_attn_split`] with every row's own position and ring.
    #[allow(clippy::too_many_arguments)]
    pub fn attn(
        &self,
        s: &Stream,
        q: &DeviceBuffer<f32>,
        q_stride: u32,
        kc: StateOff,
        vc: StateOff,
        part: &mut DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        tab: &impl Dev<u64>,
        rows: u32,
        a: DraftShape,
    ) -> Result<()> {
        const HD: u32 = crate::dspark::HEAD_DIM;
        let DraftShape { heads, kv_heads, window, ring } = a;
        if rows == 0
            || rows as usize > ROWS_MAX
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || heads / kv_heads > 8
            || window == 0
            || ring < window + rows
            || q_stride < heads * HD
            || !q_stride.is_multiple_of(4)
        {
            return Err(invalid(format!("draft attn: {rows} rows, {a:?}, q stride {q_stride}")));
        }
        need("draft attn q", q.dlen(), product(&[rows, q_stride]))?;
        need("draft attn ring", kc.len.min(vc.len), product(&[ring, kv_heads, HD]))?;
        need("draft attn part", part.dlen(), self.part_len(rows, a))?;
        need("draft attn out", out.dlen(), product(&[rows, heads, HD]))?;
        if self.tc {
            let nc = Self::key_blocks(window);
            if rows as usize != ROWS_MAX || heads != 8 * kv_heads || nc > 64 {
                return Err(invalid(format!("draft attn on tensor cores: {rows} rows, {a:?}")));
            }
            launch!(self.attn_tc[0], s, (nc, kv_heads, 1), 128, 0;
                pq = q.dptr(), qs = q_stride, pk = kc.off, pv = vc.off, pw = part.dptr(), t = Self::part(tab, false)?, h = heads, kh = kv_heads, wi = window, r = ring, sc = 1.0f32 / (HD as f32).sqrt())?;
            return launch!(self.attn_tc[1], s, (rows, heads, 1), HD, 0; pw = part.dptr(), po = out.dptr(), h = heads, n = nc);
        }
        launch!(self.attn_part, s, (16, rows, kv_heads), 256, 0;
            pq = q.dptr(), qs = q_stride, pk = kc.off, pv = vc.off, pw = part.dptr(), t = Self::part(tab, false)?, h = heads, kh = kv_heads, wi = window, r = ring, sc = 1.0f32 / (HD as f32).sqrt())?;
        launch!(self.attn_merge, s, (rows, heads, 1), HD, 0; pw = part.dptr(), po = out.dptr(), h = heads)
    }

    /// [`crate::dspark::DsparkOps::df2_select`] over the candidates of rows 1 ..= n, from every conversation's anchor.
    #[allow(clippy::too_many_arguments)]
    pub fn select(
        &self,
        s: &Stream,
        cand: (&DeviceBuffer<i32>, &DeviceBuffer<f32>),
        gate: &DeviceBuffer<f32>,
        books: (&DeviceBuffer<u16>, &DeviceBuffer<u16>),
        rank: u32,
        vocab: u32,
        token: &mut DeviceBuffer<i32>,
        n: u32,
        drawn: &mut DeviceBuffer<f32>,
        tab: &impl Dev<u64>,
    ) -> Result<()> {
        need("draft select rows", ROWS_MAX, n as usize + 1)?;
        need("draft select cand", cand.0.dlen().min(cand.1.dlen()), product(&[n, crate::dspark::DF2_TOPK]))?;
        need("draft select gate", gate.dlen(), product(&[n, rank]))?;
        need("draft select codebooks", books.0.dlen().min(books.1.dlen()), product(&[vocab, rank]))?;
        need("draft select token", token.dlen(), n as usize + 1)?;
        need("draft select drawn", drawn.dlen(), n as usize * DRAWN_WORDS)?;
        launch!(self.select, s, (1, 1, 1), 512, 0;
            ci = cand.0.dptr(), cv = cand.1.dptr(), g = gate.dptr(), pp = books.0.dptr(), ps = books.1.dptr(), r = rank, v = vocab, t = token.dptr(), nn = n, c = drawn.dptr(), tb = Self::part(tab, false)?)
    }
}

#[cfg(test)]
mod tests {
    use super::{draft_table, rows_table, DraftRow, Seg, ROWS_MAX, TABLE_WORDS};

    #[test]
    fn a_table_lists_rows_then_conversations() {
        let a = Seg { base: 0x1000, pos: 70, n: 2, k0: 0, k: 3 };
        let b = Seg { base: 0x9000, pos: 5, n: 0, k0: 3, k: 1 };
        let c = Seg { base: 0x5000, pos: 9, n: 1, k0: 4, k: 0 };
        let t = rows_table(&[a, b, c]).unwrap();
        assert_eq!(&t[..6], &[0x1000, 70, 0x1000, 71, 0x5000, 9 | 2 << 32]);
        assert!(t[6..2 * ROWS_MAX].iter().all(|&x| x == 0));
        let s = &t[2 * ROWS_MAX..];
        assert_eq!(&s[..4], &[0x1000, 70, 2, 3]);
        assert_eq!(&s[4..8], &[0x9000, 5 | 2 << 32, 3 << 32, 1]);
        assert_eq!(&s[8..12], &[0x5000, 9 | 2 << 32, 1 | 4 << 32, 0]);
        assert_eq!(s[12..].iter().sum::<u64>(), 0);
        assert_eq!(t.len(), TABLE_WORDS);
    }

    #[test]
    fn a_draft_table_lists_the_block_then_the_context() {
        let r = |base, pos, first| DraftRow { base, pos, first };
        let t = draft_table(&[r(0x10, 9, 0), r(0x10, 10, 0), r(0x20, 4, 2)], &[r(0, 0, 0), r(0x20, 3, 0)], &[(0.0, 0.0), (0.5, 2.0)]).unwrap();
        assert_eq!(&t[4 * ROWS_MAX..4 * ROWS_MAX + 3], &[0, 0x3f00_0000 | 0x4000_0000 << 32, 0]);
        assert_eq!(&t[..6], &[0x10, 9, 0x10, 10, 0x20, 4 | 2 << 32]);
        assert_eq!(&t[2 * ROWS_MAX..2 * ROWS_MAX + 4], &[0, 0, 0x20, 3]);
        assert!(draft_table(&[r(1, 0, 1)], &[], &[]).is_err());
        assert!(draft_table(&[DraftRow::default(); 9], &[], &[]).is_err());
    }

    #[test]
    fn a_table_takes_at_most_eight_rows_of_four_conversations() {
        let s = |n| Seg { base: 1, pos: 0, n, k0: 0, k: 0 };
        assert!(rows_table(&[s(4), s(4)]).is_ok());
        assert!(rows_table(&[s(4), s(5)]).is_err());
        assert!(rows_table(&[]).is_err());
        assert!(rows_table(&[s(1); 5]).is_err());
        assert!(rows_table(&[Seg { k0: 6, k: 3, ..s(1) }]).is_err());
    }
}
