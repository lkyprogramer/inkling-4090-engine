// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! One matrix for every row: the dense layers and heads.

use super::*;

/// IQ int8 kernel selection for both GGUF metadata and uploaded expert matrices.
#[derive(Clone, Copy, Debug)]
pub struct IqS8Policy {
    pub s8: bool,
    pub t128: bool,
    pub raw: bool,
    /// IQ2_XS, IQ2_S and IQ1_M have only raw-block kernels (t128r / t128w / t128s); IQ4_XS and Q4_K too, but they need no switch of their own.
    pub lb: bool,
}

impl IqS8Policy {
    pub fn from_settings() -> Self {
        let enabled = |name| matches!(astral_core::settings::var(name).as_deref(), Ok("1"));
        Self { s8: enabled("ASTRAL_Q4_IQ_S8"), t128: enabled("ASTRAL_Q4_IQ_T128"), raw: enabled("ASTRAL_Q4_IQ_RAW"), lb: enabled("ASTRAL_Q4_IQ_LB") }
    }

    pub fn eligible(self, ty: GemvType, n: u32, k: u32) -> bool {
        self.index(ty, n, k).is_some()
    }

    fn index(self, ty: GemvType, n: u32, k: u32) -> Option<usize> {
        if !self.s8 || !k.is_multiple_of(256) || !n.is_multiple_of(64) {
            return None;
        }
        let raw_lb = self.lb && self.t128 && self.raw;
        match ty {
            GemvType::Iq2Xxs => Some(0),
            GemvType::Iq3Xxs => Some(1),
            GemvType::Iq3S => Some(2),
            GemvType::Iq2Xs if raw_lb => Some(3),
            GemvType::Iq2S if raw_lb => Some(4),
            GemvType::Iq1M if raw_lb => Some(5),
            GemvType::Iq4Xs if self.t128 && self.raw => Some(6),
            GemvType::Q4K if self.t128 && self.raw => Some(7),
            _ => None,
        }
    }
}

impl Gemv {
    /// Q4-17Q H2b step 2: whether P1 prefill takes the tensor-core kernel for IQ experts (`ASTRAL_Q4_IQ_MMA`).
    /// Q4-21: with `on` [`Gemv::launch_mma`] runs IQ2_XXS / IQ3_XXS / IQ3_S matrices on the int8 kernels (`ASTRAL_Q4_IQ_S8=1`).
    /// Q4-21: [`Gemv::launch_tf32`] runs BF16 launches of more than 16 rows on f16 mma (`ASTRAL_Q4_BF16_L`), small grids in
    /// 64 x 64 tiles with `medium` (`ASTRAL_Q4_BF16_M`, the same bits).
    /// Q4-21: whether BF16 launches of more than 16 rows run on the f16 kernels (`astral_gemm_bf16_f16_l` / `_m`).
    pub fn bf16_f16(&self) -> bool {
        self.bf16_l
    }

    /// Q4-21 (`ASTRAL_Q4_HC_LAZY`): [`Gemv::launch_tf32`] of a BF16 matrix (k a multiple of 2048, more than 16 rows, the f16 kernels
    /// on) on streams normalised as they are read: x row t holds k / 2048 streams of 2048, taken as `x inv[t][stream] w[i % w.len()]`,
    /// the product `rms_groups` / `hc_inject_rms` would have stored. The same bits as `launch_tf32` on those stored values.
    #[allow(clippy::too_many_arguments)]
    /// L4 (`ASTRAL_Q4_PF_F16S`): `x` f16 streams when it holds u16 (`_mwh` / `_mwrh` where `_mw` / `_mwr` would
    /// run, else `_mnb`; the `h` forms for f16).
    pub fn launch_bf16_norm<T: DeviceCopy>(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<T>, inv: &impl Dev<f32>, w: &impl Dev<f32>, y: &mut impl DevMut<f32>, rows: u32) -> Result<()> {
        let xb = f16_streams::<T>("gemm bf16 norm")?;
        let wl = w.dlen();
        if m.ty != GemvType::Bf16
            || !self.bf16_l
            || rows <= 16
            || !m.k.is_multiple_of(2048)
            || !Self::tf32_fits(m, m.k)
            || x.dptr() % 16 != 0
            || wl == 0
            || wl % 4 != 0
            || !(m.k as usize).is_multiple_of(wl)
            || w.dptr() % 16 != 0
            || inv.dlen() < rows as usize * (m.k / 2048) as usize
        {
            return Err(invalid(format!("gemm bf16 norm: {:?} n {} k {}, {rows} rows, weight {wl}, inv {}", m.ty, m.n, m.k, inv.dlen())));
        }
        Self::check(m, x.dlen(), m.k, y.dlen(), rows)?;
        let (mut pq, mut px, mut py, mut pi, mut pw) = (m.qs.device_ptr(), x.dptr(), y.dptr(), inv.dptr(), w.dptr());
        let (mut n, mut k, mut xs, mut t, mut wp) = (m.n, m.k, m.k, rows, wl as u32);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        // _mw's 32-row blocks fill the 128 SMs only on full launches; on fewer rows the 64 x 64 tiles are faster (selftest).
        let wide = match self.bf16_mw {
            v @ 1..=4 if m.n <= 320 && rows >= 3840 => Some(match v {
                1 => (0, BF16_MW_SMEM),
                2 => (2, BF16_MW_SMEM),
                4 => (3, BF16_MW_SMEM),
                _ => (1, BF16_MW3_SMEM),
            }),
            _ => None,
        };
        let wide = wide.filter(|_| !xb || matches!(self.bf16_mw, 1 | 2));
        let cfg = match wide {
            Some((i, smem)) => LaunchConfig { grid: (rows.div_ceil(32), 1, 1), block: (if i == 3 { 512 } else { 256 }, 1, 1), shared_mem_bytes: smem },
            None => LaunchConfig { grid: (m.n.div_ceil(64), rows.div_ceil(64), 1), block: (256, 1, 1), shared_mem_bytes: 0 },
        };
        let mut params = [param(&mut pq), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut t), param(&mut psc), param(&mut pi), param(&mut pw), param(&mut wp)];
        // SAFETY: params match astral_gemm_bf16_f16_mn, _mw, _mwr, _mw3 and _mw16 (the last four taken only with n <= 320, the outputs of its block)
        // and, x f16, _mnh / _mwh / _mwrh (the same element counts, 8-byte reads at multiples of 4 values); plane validated
        // at upload, x / y by `check` (x stride k), inv holds k / 2048 values per row and the weight's length divides k and is a
        // multiple of 4 (every 16-byte read in bounds and aligned).
        unsafe {
            match (wide, xb) {
                (Some(_), true) => self.bf16_mwh_fn[usize::from(self.bf16_mw == 2)].launch(cfg, stream, &mut params),
                (None, true) => self.bf16_mnh_fn.launch(cfg, stream, &mut params),
                (Some((i, _)), false) => self.bf16_mw_fn[i].launch(cfg, stream, &mut params),
                (None, false) => self.bf16_mn_fn.launch(cfg, stream, &mut params),
            }
        }
    }

    /// Q4-21 (`ASTRAL_Q4_BF16_MW`): [`Gemv::launch_bf16_norm`] through `astral_gemm_bf16_f16_mw` (1) / `_mwr` (2) / `_mw3` (3) / `_mw16`
    /// (4) where n <= 320 and rows >= 3840; anything else: off.
    pub fn set_bf16_mw(&mut self, v: u8) {
        self.bf16_mw = if matches!(v, 1..=4) { v } else { 0 };
    }

    pub fn set_bf16_l(&mut self, on: bool, medium: bool) {
        self.bf16_l = on;
        self.bf16_m = medium;
    }

    pub fn set_iq_t128(&mut self, on: bool) {
        self.iq_s8_policy.t128 = on;
    }

    /// 0 = off, 1 = `astral_gemm_q8_0_s8_lw`, 2 = `_lw2`, 4 = `_lw4`, 5 / 6 = `_lwn` from n 2048 / for every n (else `_lw`); anything
    /// else: off.
    pub fn set_s8_lw(&mut self, v: u8) {
        self.s8_lw = if matches!(v, 1 | 2 | 4 | 5 | 6) { v } else { 0 };
    }

    pub fn set_s8_sc(&mut self, on: bool) {
        self.s8_sc = on;
    }

    pub fn set_iq_w8(&mut self, on: bool) {
        self.iq_w8 = on;
    }

    /// Q4-21: with `on` (and IQ_S8, IQ_T128, IQ_RAW) IQ2_XS, IQ2_S and IQ1_M take the raw-block int8 kernels.
    pub fn set_iq_lb(&mut self, on: bool) {
        self.iq_s8_policy.lb = on;
    }

    pub fn set_iq_raw(&mut self, on: bool) {
        self.iq_s8_policy.raw = on;
    }

    /// Q4-21: the work-item size [`Gemv::launch_mma`] expects for `m` (its items from [`Gemv::moe_mma_items_tok`]): 128 when
    /// `m` takes the IQ int8 kernel and ASTRAL_Q4_IQ_T128 is on, else [`MMA_TOKENS`].
    pub fn iq_s8_tok(&self, m: &GemvMatrix) -> u32 {
        match self.iq_s8_index(m) {
            Some(_) if self.iq_s8_policy.t128 => 128,
            _ => MMA_TOKENS as u32,
        }
    }

    /// The current IQ dispatch settings, including changes made by the kernel setters.
    pub fn iq_s8_policy(&self) -> IqS8Policy {
        self.iq_s8_policy
    }

    /// Whether [`Gemv::launch_mma`] takes an IQ int8 kernel for `m`, reading only the int8 values and their scales.
    pub fn iq_s8_eligible(&self, m: &GemvMatrix) -> bool {
        self.iq_s8_index(m).is_some()
    }

    pub(super) fn iq_s8_index(&self, m: &GemvMatrix) -> Option<usize> {
        self.iq_s8_policy.index(m.ty, m.n, m.k)
    }

    pub fn set_iq_s8(&mut self, on: bool) {
        self.iq_s8_policy.s8 = on;
    }

    pub fn iq_mma(&self) -> bool {
        self.iq_mma
    }

    /// Q4-14d (both off by default; `ASTRAL_P1_PREFILL=dense|moe|all`): callers route launches of more than 8 tokens
    /// (prefill) of BF16 matrices through [`Gemv::launch_tf32`] (`dense`) and routed experts through
    /// [`Gemv::launch_mma`] (`moe`). The prefill's bits change (P1); verify and decode keep P0.
    pub fn set_p1_prefill(&mut self, dense: bool, moe: bool) {
        (self.p1_dense, self.p1_moe) = (dense, moe);
    }

    /// The [`Gemv::set_p1_prefill`] setting, `(dense, moe)`.
    pub fn p1_prefill(&self) -> (bool, bool) {
        (self.p1_dense, self.p1_moe)
    }

    /// Q4-14d: whether [`Gemv::launch_tf32`] takes `m` with rows `x_stride` floats apart: one BF16 or (Q4-17a) Q8_0
    /// matrix, `k % 32 == 0` and `x_stride % 4 == 0`.
    pub fn tf32_fits(m: &GemvMatrix, x_stride: u32) -> bool {
        matches!(m.ty, GemvType::Bf16 | GemvType::Q8_0) && m.plain_rows() && m.n_mats == 1 && m.k.is_multiple_of(32) && x_stride.is_multiple_of(4)
    }

    /// Q4-14d: `y[t] = W x[t]` for `t < rows` of a BF16 matrix on tensor cores, TF32 activations and f32 sums
    /// (gemv.cu `astral_gemm_bf16_tf32`); Q4-17a: of a Q8_0 matrix (`astral_gemm_q8_0_tf32`, each block's partial sum
    /// times its scale). A row's outputs do not depend on `rows`; they differ from [`Gemv::launch`]'s by the
    /// activations' TF32 rounding and the order of the sums.
    pub fn launch_tf32(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>, rows: u32) -> Result<()> {
        if !Self::tf32_fits(m, x_stride) || rows == 0 || x.dptr() % 16 != 0 {
            return Err(invalid(format!("gemm tf32: {:?} x{} n {} k {}, x stride {x_stride}, {rows} rows", m.ty, m.n_mats, m.n, m.k)));
        }
        Self::check(m, x.dlen(), x_stride, y.dlen(), rows)?;
        let (mut pq, mut pa, mut px, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x.dptr(), y.dptr());
        let (mut n, mut k, mut xs, mut t) = (m.n, m.k, x_stride, rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        // 64 x 64 tiles, or 32 x 32 when those would leave fewer than 256 blocks (two per SM of a 4090); both entries sum
        // every output in the same order, so the choice does not change a bit.
        let big = m.n.div_ceil(64) * rows.div_ceil(64) >= 256;
        let tile = if big { 64 } else { 32 };
        let mut cfg = LaunchConfig { grid: (m.n.div_ceil(tile), rows.div_ceil(tile), 1), block: (128, 1, 1), shared_mem_bytes: 0 };
        if m.ty == GemvType::Q8_0 {
            if self.dense_s8 && rows >= 256 && m.n >= 1024 {
                let mut ws = self.s8_ws.lock().map_err(|_| invalid("gemm s8: workspace lock poisoned".into()))?;
                if let Some((qa, cap)) = ws.as_mut()
                    && (m.k as usize) * (rows as usize) <= *cap
                {
                    (qa.k, qa.max_slots) = (m.k, (*cap / m.k as usize) as u32);
                    self.quantize(stream, x, x_stride, rows, qa)?;
                    self.s8_fills.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return self.launch_q8_s8_l(stream, m, qa, rows, y);
                }
            }
            let large = self.q8_f16 && self.q8_l && rows >= 256;
            if m.q6 && self.q8_f16 && !large {
                let f = &self.f16q6[if big { 0 } else { 1 }];
                let mut params = [param(&mut pq), param(&mut pa), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut t), param(&mut psc)];
                // SAFETY: params match GEMM_Q8_ENTRY in gemv/dense_f16.cuh; upload_q6 sized the packed rows
                // (n of 3 k / 4 bytes, k % 32 == 0, so every 8- and 4-byte load is aligned and inside its row) and the scales;
                // x / y as for the Q8_0 entries.
                return unsafe { f.launch(cfg, stream, &mut params) };
            }
            // L4: a six-bit matrix on the other paths reads its Q8_0 copy (the int8 path unpacks in launch_q8_s8_l).
            pq = self.q6_planes(stream, m)?;
            if large {
                cfg = LaunchConfig { grid: (m.n.div_ceil(128), rows.div_ceil(128), 1), block: (256, 1, 1), shared_mem_bytes: 0 };
            }
            let f = match (self.q8_f16, big) {
                _ if large => &self.f16q_l,
                (false, true) => &self.tf32q,
                (false, false) => &self.tf32q_s,
                (true, true) => &self.f16q,
                (true, false) => &self.f16q_s,
            };
            let mut params = [param(&mut pq), param(&mut pa), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut t), param(&mut psc)];
            // SAFETY: params match the GEMM_Q8_ENTRY kernels in gemv/dense_f16.cuh (the same signature); the value plane (k bytes per row) and the
            // scale plane (k / 32 f16 per row) were validated at upload and x / y by `check`; k % 32 == 0 (each 16-byte
            // cp.async stays inside a row's block), x_stride % 4 == 0 and x 16-byte aligned; rows past `rows` or n are
            // zero-filled, not read.
            return unsafe { f.launch(cfg, stream, &mut params) };
        }
        // P1 launches only (more than 16 rows, as the other Q4-21 options), so a row's bits depend on its launch exactly as before.
        let large = self.bf16_l && m.ty == GemvType::Bf16 && rows > 16;
        let medium = large && self.bf16_m && m.n.div_ceil(128) * rows.div_ceil(128) < 128;
        if medium {
            cfg = LaunchConfig { grid: (m.n.div_ceil(64), rows.div_ceil(64), 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        } else if large {
            cfg = LaunchConfig { grid: (m.n.div_ceil(128), rows.div_ceil(128), 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        }
        let f = match big {
            _ if medium => &self.bf16_m_fn,
            _ if large => &self.bf16_l_fn,
            true => &self.tf32,
            false => &self.tf32_s,
        };
        let mut params = [param(&mut pq), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut t), param(&mut psc)];
        // SAFETY: params match both GEMM_TF32_ENTRY kernels and astral_gemm_bf16_f16_l / _m in gemv.cu (the same signature); the plane was validated at upload and x / y by `check`;
        // k % 32 == 0, x_stride % 4 == 0 and the 16-byte alignment of x keep every cp.async in bounds and aligned, and
        // rows past `rows` or n are zero-filled, not read.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// L4 (v3.0.442, B class, `ASTRAL_Q4_DENSE_TC_MIN`): `y[t] = W x[t]` for `t < rows <= 8` of a six-bit dense matrix
    /// ([`GemvMatrix::q6`]) on tensor cores (gemv.cu `astral_gemv_q6_mma`: f16 activations, f32 sums). A row's outputs do not
    /// depend on `rows`; they differ from [`Gemv::launch_ids`]'s by the activations' f16 rounding and the order of the sums.
    pub fn launch_q6_mma(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>, rows: u32) -> Result<()> {
        if !m.q6 || m.n_mats != 1 || m.n == 0 || !(1..=8).contains(&rows) || !m.k.is_multiple_of(32) || !x_stride.is_multiple_of(2) || x.dptr() % 8 != 0 {
            return Err(invalid(format!("gemv q6 mma: q6 {} x{} n {} k {}, x stride {x_stride}, {rows} rows", m.q6, m.n_mats, m.n, m.k)));
        }
        Self::check(m, x.dlen(), x_stride, y.dlen(), rows)?;
        let (mut pq, mut pa, mut px, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x.dptr(), y.dptr());
        let (mut n, mut k, mut xs, mut t) = (m.n, m.k, x_stride, rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        // L4 (v3.0.478, ASTRAL_Q4_Q6MMA_PIPE=1): the same bits, rows and x staged Q6P_STAGES chunks deep.
        let pipe = self.q6_mma_pipe_fits(m, x, x_stride);
        let (f, smem) = if pipe { (&self.q6_mma_p, Q6P_STAGES * (16 * 208 + 1056 * rows) + 8 * 16 * 8 * 4) } else { (&self.q6_mma, 0) };
        let cfg = LaunchConfig { grid: (m.n.div_ceil(16), 1, 1), block: (256, 1, 1), shared_mem_bytes: smem };
        let mut params = [param(&mut pq), param(&mut pa), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut t), param(&mut psc)];
        // SAFETY: params match astral_gemv_q6_mma{,_p} in gemv.cu; upload_q6 sized the packed rows (n of 3 k / 4 bytes:
        // nibble words then 16-bit high pairs, every 8-byte load aligned since k % 32 == 0; _p's 16-byte copies aligned
        // since k % 256 == 0) and the scale plane (k / 32 f16 per row); rows past n read the last row and are not written; x / y were
        // checked by `check` (x 8-byte aligned, stride even, rows <= 8; for _p x 16-byte aligned and the stride a multiple of 4, so
        // its 16-byte x copies stay inside the rows `check` admitted); _p's stages fit the dynamic shared memory set at load.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// L4 (v3.0.445, B class, `ASTRAL_Q4_BF16_TC_MIN`): whether [`Gemv::launch_bf16_mma`] takes `m` and `x`.
    pub fn bf16_mma_fits(m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32) -> bool {
        m.ty == GemvType::Bf16 && m.n_mats == 1 && m.n > 0 && m.k.is_multiple_of(512) && x_stride.is_multiple_of(4) && x.dptr() % 16 == 0
    }

    /// L4 (v3.0.445, B class, `ASTRAL_Q4_BF16_TC_MIN`): `y[t] = W x[t]` for `t < rows <= 8` of a bf16 matrix on tensor cores
    /// (gemv.cu `astral_gemv_bf16_mma`: f16 activations, f32 sums). A row's outputs do not depend on `rows`; they differ from
    /// [`Gemv::launch_ids`]'s by the activations' f16 rounding and the order of the sums.
    pub fn launch_bf16_mma(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>, rows: u32) -> Result<()> {
        if !Self::bf16_mma_fits(m, x, x_stride) || !(1..=8).contains(&rows) {
            return Err(invalid(format!("gemv bf16 mma: {:?} x{} n {} k {}, x stride {x_stride}, {rows} rows", m.ty, m.n_mats, m.n, m.k)));
        }
        Self::check(m, x.dlen(), x_stride, y.dlen(), rows)?;
        let (mut pq, mut px, mut py) = (m.qs.device_ptr(), x.dptr(), y.dptr());
        let (mut n, mut k, mut xs, mut t) = (m.n, m.k, x_stride, rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let cfg = LaunchConfig { grid: (m.n.div_ceil(16), 1, 1), block: (1024, 1, 1), shared_mem_bytes: 0 };
        let mut params = [param(&mut pq), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut t), param(&mut psc)];
        // SAFETY: params match astral_gemv_bf16_mma in gemv.cu; the plane holds n rows of k bf16 (8-byte reads at multiples
        // of 4 values, k % 512 == 0), rows past n read the last row and are not written; x / y
        // were checked by `check` (x 16-byte aligned, stride a multiple of 4, rows <= 8).
        unsafe { self.bf16_mma.launch(cfg, stream, &mut params) }
    }

    /// L4 (v3.0.478, `ASTRAL_Q4_Q6MMA_PIPE`): whether [`Gemv::launch_q6_mma`] takes the pipelined form for `m` and `x` when it
    /// runs 8 warps: fewer than [`Q6P_MAX_BLOCKS`] row blocks, k % 256 == 0, x 16-byte aligned with a stride of a multiple of 4.
    pub fn q6_mma_pipe_fits(&self, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32) -> bool {
        self.q6_mma_pipe && m.n.div_ceil(16) < Q6P_MAX_BLOCKS && m.k.is_multiple_of(256) && x_stride.is_multiple_of(4) && x.dptr() % 16 == 0
    }

    /// L4 (v3.0.478, `ASTRAL_Q4_Q6MMA_PIPE`): the pipelined form of [`Gemv::launch_q6_mma`] (the same bits).
    pub fn set_q6_mma_pipe(&mut self, on: bool) {
        self.q6_mma_pipe = on;
    }

    /// Q4-21: whether large Q8_0 launches of [`Gemv::launch_tf32`] run on int8 mma (`ASTRAL_Q4_DENSE_S8=1`).
    pub fn dense_s8(&self) -> bool {
        self.dense_s8
    }

    pub fn set_dense_s8(&mut self, on: bool) {
        self.dense_s8 = on;
    }

    /// Q4-21 (`ASTRAL_Q4_PREQ`): whether [`Gemv::launch_tf32`] of `m` over `rows` quantises its activations per 32 values into the
    /// int8 workspace and runs the int8 GEMM, so that a producer may write that workspace itself ([`Gemv::launch_s8_with`]).
    pub fn s8_per32(&self, m: &GemvMatrix, rows: u32) -> bool {
        m.ty == GemvType::Q8_0
            && self.dense_s8
            && rows >= 256
            && m.n >= 1024
            && m.n_mats == 1
            && Self::tf32_fits(m, m.k)
            && self.s8_ws.lock().ok().is_some_and(|w| w.as_ref().is_some_and(|(_, cap)| (m.k as usize) * (rows as usize) <= *cap))
    }

    /// Q4-21 (`ASTRAL_Q4_PREQ`): the int8 GEMM of [`Gemv::launch_tf32`] (where [`Gemv::s8_per32`]) on activations `fill` writes into
    /// the workspace (`rows` vectors of `m.k`, quantised per 32 as [`Gemv::quantize`] would): the same bits as `launch_tf32` on the
    /// unquantised values, without them.
    pub fn launch_s8_with(&self, stream: &Stream, m: &GemvMatrix, rows: u32, y: &mut impl DevMut<f32>, fill: impl FnOnce(&mut QAct) -> Result<()>) -> Result<()> {
        if !self.s8_per32(m, rows) {
            return Err(invalid(format!("gemm s8 with: {:?} n {} k {}, {rows} rows", m.ty, m.n, m.k)));
        }
        let mut ws = self.s8_ws.lock().map_err(|_| invalid("gemm s8: workspace lock poisoned".into()))?;
        let (qa, cap) = ws.as_mut().ok_or_else(|| invalid("gemm s8 with: no workspace".into()))?;
        (qa.k, qa.max_slots) = (m.k, (*cap / m.k as usize) as u32);
        fill(qa)?;
        self.s8_fills.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if qa.slots != rows || qa.k != m.k {
            return Err(invalid(format!("gemm s8 with: activations hold {} x {}, want {rows} x {}", qa.slots, qa.k, m.k)));
        }
        self.launch_q8_s8_l(stream, m, qa, rows, y)
    }

    /// Q4-21 (`ASTRAL_Q4_MIX_Q`): `fill` writes `rows` vectors of `k` into the int8 workspace (quantised per 32 as [`Gemv::quantize`]
    /// would); returns the fill's number for [`Gemv::launch_s8_filled`].
    pub fn s8_fill(&self, k: u32, rows: u32, fill: impl FnOnce(&mut QAct) -> Result<()>) -> Result<u64> {
        let mut ws = self.s8_ws.lock().map_err(|_| invalid("gemm s8: workspace lock poisoned".into()))?;
        let (qa, cap) = ws.as_mut().ok_or_else(|| invalid("gemm s8 fill: no workspace".into()))?;
        if k == 0 || (k as usize) * (rows as usize) > *cap {
            return Err(invalid(format!("gemm s8 fill: {rows} x {k} past the workspace ({cap})")));
        }
        (qa.k, qa.max_slots) = (k, (*cap / k as usize) as u32);
        fill(qa)?;
        if qa.slots != rows || qa.k != k {
            return Err(invalid(format!("gemm s8 fill: activations hold {} x {}, want {rows} x {k}", qa.slots, qa.k)));
        }
        Ok(self.s8_fills.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1)
    }

    /// Q4-21 (`ASTRAL_Q4_MIX_Q`): the int8 GEMM of [`Gemv::launch_tf32`] (where [`Gemv::s8_per32`]) on the workspace as fill `fill`
    /// of [`Gemv::s8_fill`] left it: the same bits as `launch_tf32` on the values that fill quantised. An error if anything filled
    /// the workspace since.
    pub fn launch_s8_filled(&self, stream: &Stream, m: &GemvMatrix, rows: u32, y: &mut impl DevMut<f32>, fill: u64) -> Result<()> {
        if !self.s8_per32(m, rows) {
            return Err(invalid(format!("gemm s8 filled: {:?} n {} k {}, {rows} rows", m.ty, m.n, m.k)));
        }
        let ws = self.s8_ws.lock().map_err(|_| invalid("gemm s8: workspace lock poisoned".into()))?;
        let (qa, _) = ws.as_ref().ok_or_else(|| invalid("gemm s8 filled: no workspace".into()))?;
        let now = self.s8_fills.load(std::sync::atomic::Ordering::Relaxed);
        if now != fill || qa.slots != rows || qa.k != m.k {
            return Err(invalid(format!("gemm s8 filled: fill {fill}, workspace at fill {now} with {} x {} (want {rows} x {})", qa.slots, qa.k, m.k)));
        }
        self.launch_q8_s8_l(stream, m, qa, rows, y)
    }

    /// Q4-21: the activations' workspace of the int8 launches: `rows` vectors of up to `k` values (smaller ones fall back to
    /// the f16 kernels).
    pub fn reserve_s8_workspace(&self, ctx: &std::sync::Arc<astral_gpu::Context>, k: u32, rows: u32) -> Result<()> {
        let qa = QAct::new(ctx, k, rows)?;
        *self.s8_ws.lock().map_err(|_| invalid("gemm s8: workspace lock poisoned".into()))? = Some((qa, k as usize * rows as usize));
        Ok(())
    }

    /// L4 (v3.0.435): the bytes each stream's six-bit unpack workspace starts with (the largest six-bit matrix's n k), so that a
    /// first prefill does not grow it (a growth waits for the stream to drain).
    pub fn reserve_q6_workspace(&self, bytes: usize) {
        self.q6_cap.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// L4 (v3.0.435): allocates `stream`'s six-bit unpack workspace ([`Gemv::reserve_q6_workspace`] bytes) if it has none.
    pub fn reserve_q6_stream(&self, stream: &Stream) -> Result<()> {
        let mut ws = self.q6_ws.lock().map_err(|_| invalid("gemm q6: workspace lock poisoned".into()))?;
        let cap = self.q6_cap.load(std::sync::atomic::Ordering::Relaxed);
        if cap > 0 && !ws.iter().any(|(s, _)| *s == stream.id()) {
            ws.push((stream.id(), DeviceBuffer::zeroed(stream.context(), cap)?));
        }
        Ok(())
    }

    /// L4 (v3.0.435): the Q8_0 values plane of `m` for the prefill GEMMs: `m.qs` itself, or for a six-bit matrix
    /// ([`GemvMatrix::q6`]) a copy unpacked on `stream` into that stream's workspace (stream order keeps each copy until the
    /// GEMM after it has read it; a workspace grows only after the stream has drained, so no queued GEMM loses its copy).
    pub fn q6_planes(&self, stream: &Stream, m: &GemvMatrix) -> Result<DevicePtr> {
        if !m.q6 {
            return Ok(m.qs.device_ptr());
        }
        let need = m.n as usize * m.k as usize;
        let mut ws = self.q6_ws.lock().map_err(|_| invalid("gemm q6: workspace lock poisoned".into()))?;
        let id = stream.id();
        let i = match ws.iter().position(|(s, _)| *s == id) {
            Some(i) => i,
            None => {
                let cap = need.max(self.q6_cap.load(std::sync::atomic::Ordering::Relaxed));
                ws.push((id, DeviceBuffer::zeroed(stream.context(), cap)?));
                ws.len() - 1
            }
        };
        if ws[i].1.len() < need {
            stream.synchronize()?;
            ws[i].1 = DeviceBuffer::zeroed(stream.context(), need)?;
        }
        let (mut p6, mut p8, mut n, mut k) = (m.qs.device_ptr(), ws[i].1.device_ptr(), m.n, m.k);
        let groups = (need / 8) as u64;
        let cfg = LaunchConfig { grid: (u32::try_from(groups.div_ceil(256)).map_err(|_| invalid(format!("gemm q6: {groups} groups")))?, 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        let mut params = [param(&mut p6), param(&mut p8), param(&mut n), param(&mut k)];
        // SAFETY: params match astral_q6_to_q8 in gemv.cu: upload_q6 sized the packed rows (n of 3 k / 4 bytes, k % 32 == 0) and the
        // workspace holds n k bytes; the kernel writes group g < n k / 8 only.
        unsafe { self.q6_to_q8.launch(cfg, stream, &mut params)? };
        Ok(p8)
    }

    /// Q4-21: `y[t] = W x[t]` for `t < rows` of a Q8_0 matrix on int8 mma (`astral_gemm_q8_0_s8_l`) from activations
    /// quantised by [`Gemv::quantize`] (`x.k == m.k`); the outputs are bit for bit [`Gemv::launch_items`]'s.
    pub fn launch_q8_s8_l(&self, stream: &Stream, m: &GemvMatrix, x: &QAct, rows: u32, y: &mut impl DevMut<f32>) -> Result<()> {
        if m.ty != GemvType::Q8_0 || !m.plain_rows() || m.n_mats != 1 || !m.k.is_multiple_of(32) || x.k != m.k || rows == 0 || rows > x.slots || (x.slots == 1 && rows > 1) {
            return Err(invalid(format!("gemm s8: {:?} x{} n {} k {}, activations k {} slots {}, {rows} rows", m.ty, m.n_mats, m.n, m.k, x.k, x.slots)));
        }
        if y.dlen() < rows as usize * m.n as usize {
            return Err(invalid(format!("gemm s8: y holds {}, need {} x {}", y.dlen(), rows, m.n)));
        }
        let (pq8, pd) = x.planes();
        let (mut pq, mut pa, mut px, mut pxd, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), pq8, pd, y.dptr());
        let (mut n, mut k, mut t) = (m.n, m.k, rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let lwn = m.k.is_multiple_of(256) && (self.s8_lw == 6 || (self.s8_lw == 5 && m.n >= 2048));
        let (f, smem) = if self.s8_lw == 4 && m.k.is_multiple_of(256) {
            (&self.s8_lw_fn[2], S8W4_SMEM)
        } else if lwn {
            (&self.s8_lwn_fn, S8LWN_SMEM)
        } else if self.s8_lw > 0 && m.k.is_multiple_of(256) {
            (&self.s8_lw_fn[if self.s8_lw == 2 { 1 } else { 0 }], 0)
        } else if self.s8_sc && m.k.is_multiple_of(256) {
            (&self.s8_lc_fn, 0)
        } else {
            (&self.s8_l_fn, 0)
        };
        // L4: a six-bit matrix of at most Q6_S8_FUSED_ROWS rows runs s8_lw's six-bit form on its packed rows (it unpacks every
        // weight tile once per 128-token tile: window 36 found it 2% slower than one unpack at 4096 rows); otherwise the kernel
        // runs on the matrix's unpacked Q8_0 copy.
        let f = if m.q6 && rows <= Q6_S8_FUSED_ROWS && std::ptr::eq(f, &self.s8_lw_fn[0]) {
            &self.s8_lw_q6
        } else {
            pq = self.q6_planes(stream, m)?;
            f
        };
        let bn = if lwn { 256 } else { 128 };
        let cfg = LaunchConfig { grid: (m.n.div_ceil(bn), rows.div_ceil(128), 1), block: (256, 1, 1), shared_mem_bytes: smem };
        let mut params = [param(&mut pq), param(&mut pa), param(&mut px), param(&mut pxd), param(&mut py), param(&mut n), param(&mut k), param(&mut t), param(&mut psc)];
        // SAFETY: params match astral_gemm_q8_0_s8_l (and _lwn, 256-row tiles on a grid of n / 256); the planes were validated at upload (k bytes and k / 32 f16 scales per row), the
        // activations hold `rows` quantised vectors of k (int8 and k / 32 scales) and y rows x n; k % 32 == 0 keeps every 16-byte
        // cp.async inside a row, and rows past `rows` or n read clamped rows and are not stored.
        unsafe { f.launch(cfg, stream, &mut params) }
    }
}

#[cfg(test)]
mod tests {
    use super::{GemvType::*, IqS8Policy};

    #[test]
    fn iq_s8_formats_and_shapes() {
        let all = IqS8Policy { s8: true, t128: true, raw: true, lb: true };
        let disabled = IqS8Policy { s8: false, ..all };
        for (si, ty) in [Iq2Xxs, Iq3Xxs, Iq3S, Iq2Xs, Iq2S, Iq1M].into_iter().enumerate() {
            assert_eq!(all.index(ty, 64, 256), Some(si));
            for (lb, t128, raw) in [(false, true, true), (true, false, true), (true, true, false), (false, false, false)] {
                let policy = IqS8Policy { lb, t128, raw, ..all };
                assert_eq!(policy.eligible(ty, 1024, 2048), si < 3, "{ty:?} {policy:?}");
            }
            assert!(!disabled.eligible(ty, 64, 256));
            assert!(!all.eligible(ty, 80, 256));
            assert!(!all.eligible(ty, 64, 320));
        }
        assert_eq!((all.index(Iq4Xs, 64, 256), all.index(Q4K, 64, 256)), (Some(6), Some(7)));
        for (lb, t128, raw) in [(false, true, true), (true, false, true), (true, true, false), (false, false, false)] {
            for ty in [Iq4Xs, Q4K] {
                assert_eq!(IqS8Policy { lb, t128, raw, ..all }.eligible(ty, 1024, 2048), t128 && raw);
                assert!(!disabled.eligible(ty, 64, 256) && !all.eligible(ty, 80, 256) && !all.eligible(ty, 64, 320));
            }
        }
        for ty in [F32, Bf16, Q8_0, Nvfp4] {
            assert!(!all.eligible(ty, 64, 256));
        }
    }
}
