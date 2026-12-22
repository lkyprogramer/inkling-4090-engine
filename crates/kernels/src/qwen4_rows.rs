// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! KV-3 (`ASTRAL_Q4_LAZY`): launchers for the kernels of `cu/qwen4.cu` that read or write a conversation's state, in the forms that
//! take a rows table ([`rows_table`]): the rows of one verify may belong to several conversations, and the rows kept of the verify
//! before update the recurrent state at the start of the next one. A state buffer is passed as its offset from the base of a
//! conversation's state ([`StateOff`]), whose layout all conversations share.

use crate::qwen4::{sparse_max_splits, sparse_workspace, Q4_HD, TOPK_SEG_CAP, TOPK_SEG_S};
use crate::KernelRegistry;
use astral_core::{AstralError, Result};
use astral_gpu::{param, Dev, DevMut, DeviceCopy, Function, LaunchConfig, Stream};

/// Rows of one table, and conversations (`KV3_ROWS`, the `SegT` entries after them).
pub const ROWS_MAX: usize = 8;
pub const SEGS_MAX: usize = 4;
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
    idx_blocks: Function,
    idx_score: Function,
    topk_seg: Function,
    topk_merge: Function,
    attn_prep8: Function,
    attn_sparse8: Function,
    attn_merge: Function,
}

impl Qwen4Rows {
    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        let f = |n: &str| reg.function("qwen4", n);
        let topk_merge = f("astral_q4_idx_topk_merge_l")?;
        topk_merge.set_max_dynamic_shared(TOPK_SEG_CAP * 8)?;
        Ok(Self {
            conv_silu: f("astral_q4_conv_silu_l")?,
            conv_state: f("astral_q4_conv_state_l")?,
            gdn_recur: f("astral_q4_gdn_recur_l")?,
            ple_conv: f("astral_q4_ple_conv_l")?,
            ple_conv_state: f("astral_q4_ple_conv_state_l")?,
            idx_store: f("astral_q4_idx_store_l")?,
            idx_blocks: f("astral_q4_idx_blocks_l")?,
            idx_score: f("astral_q4_idx_score_rt_l")?,
            topk_seg: f("astral_q4_idx_topk_seg_l")?,
            topk_merge,
            attn_prep8: f("astral_q4_attn_prep8_l")?,
            attn_sparse8: f("astral_q4_attn_sparse8_l")?,
            attn_merge: f("astral_q4_attn_sparse_merge_l")?,
        })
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

    /// The delta rule over the kept rows of `prev` (the state is stored after them), then over the new rows of `cur` into `out`.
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
        need("idx qi", qi.dlen(), n * (x.heads * x.dim) as usize)?;
        let ring = u32::try_from(raw.len / dim).map_err(|_| invalid("idx ring".into()))?;
        need("idx raw keys", ring as usize, x.capacity.min(ROWS_MAX as u32 + x.compress - 1) as usize)?;
        need("idx block keys", bkeys.len, (x.capacity / x.compress * x.dim) as usize)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        launch!(self.idx_store, s, (x.heads + 1, rows, 1), x.dim, 0;
            a = qk.dptr(), rs = stride as u32, of = off as u32, q = qn.dptr(), i = qi.dptr(), r = raw.off, t = tab.dptr(), h = x.heads, d = x.dim, ro = x.rotary, th = x.theta, e = x.eps, cap = x.capacity, rg = ring)?;
        launch!(self.idx_blocks, s, (rows / x.compress + 1, segs, 1), x.dim, 0;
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
    /// the kept blocks of every row in segments.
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
        need("idx qi", qi.dlen(), n * (x.heads * x.dim) as usize)?;
        need("idx block keys", bkeys.len, (nb * x.dim) as usize)?;
        need("idx scores", scores.dlen(), n * nb as usize)?;
        need("idx kept", kept.dlen(), Self::kept_rows(x, k, rows) * k as usize)?;
        need("idx nkept", nkept.dlen(), n)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        launch!(self.idx_score, s, (nb.div_ceil(64), segs, 1), 256, ROWS_MAX as u32 * 4 * x.heads * x.dim;
            q = qi.dptr(), b = bkeys.off, sc = scores.dptr(), t = tab.dptr(), h = x.heads, d = x.dim, c = x.compress, m = nb, t0 = 0u32, r = rows, rt = ROWS_MAX as u32)?;
        let parts = nb.div_ceil(TOPK_SEG_S);
        let wi = kept.dptr() + u64::from(rows * k) * 4;
        let wn = wi + u64::from(rows * parts * k) * 4;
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
        need("attn q out", q_out.dlen(), n * (a.heads * hd) as usize)?;
        need("attn gate out", gate_out.dlen(), n * (a.heads * hd) as usize)?;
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

    /// [`crate::qwen4::Qwen4Ops::attn_sparse8`] with a rows table.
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
    ) -> Result<()> {
        let n = rows as usize;
        if a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) || compress == 0 || n == 0 || n > ROWS_MAX {
            return Err(invalid(format!("qwen4 rows attn_sparse8: {a:?} c {compress} rows {rows}")));
        }
        let max_splits = sparse_max_splits(k);
        need("sparse q", q.dlen(), n * (a.heads * Q4_HD) as usize)?;
        Self::kv_need(kv, a)?;
        need("sparse workspace", work.dlen(), sparse_workspace(rows, a.heads, max_splits))?;
        need("sparse out", out.dlen(), n * (a.heads * Q4_HD) as usize)?;
        need("sparse kept", kept.dlen(), n * k as usize)?;
        need("sparse nkept", nkept.dlen(), n)?;
        need("table", tab.dlen(), TABLE_WORDS)?;
        launch!(self.attn_sparse8, s, (a.heads, max_splits, rows), 128, 0;
            pq = q.dptr(), kc = kv.kc.off, vc = kv.vc.off, ks = kv.ks.off, vs = kv.vs.off, w = work.dptr(), ke = kept.dptr(), nk = nkept.dptr(), kk = k, t = tab.dptr(),
            h = a.heads, kh = a.kv_heads, sc = 1.0f32 / (Q4_HD as f32).sqrt(), c = compress, cap = a.capacity, ms = max_splits)?;
        launch!(self.attn_merge, s, (a.heads, rows, 1), 256, 0; w = work.dptr(), o = out.dptr(), nk = nkept.dptr(), t = tab.dptr(), c = compress, cap = a.capacity, ms = max_splits)
    }
}

#[cfg(test)]
mod tests {
    use super::{rows_table, Seg, ROWS_MAX, TABLE_WORDS};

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
    fn a_table_takes_at_most_eight_rows_of_four_conversations() {
        let s = |n| Seg { base: 1, pos: 0, n, k0: 0, k: 0 };
        assert!(rows_table(&[s(4), s(4)]).is_ok());
        assert!(rows_table(&[s(4), s(5)]).is_err());
        assert!(rows_table(&[]).is_err());
        assert!(rows_table(&[s(1); 5]).is_err());
        assert!(rows_table(&[Seg { k0: 6, k: 3, ..s(1) }]).is_err());
    }
}
