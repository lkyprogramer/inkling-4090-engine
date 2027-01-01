// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! One GEMV a row, each row with a matrix of its own.

use super::*;

impl Gemv {
    pub(super) fn check(m: &GemvMatrix, x_len: usize, x_stride: u32, y_len: usize, slots: u32) -> Result<()> {
        if slots == 0 || !x_stride.is_multiple_of(4) {
            return Err(invalid("gemv: need slots > 0 and x_stride % 4 == 0".into()));
        }
        let need_x = (slots as usize - 1) * x_stride as usize + m.k as usize;
        if x_len < need_x || y_len < slots as usize * m.n as usize {
            return Err(invalid(format!("gemv: x {x_len} (need {need_x}) / y {y_len} (need {}) too small", slots * m.n)));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn raw(&self, stream: &Stream, m: &GemvMatrix, x: DevicePtr, x_stride: u32, y: DevicePtr, slots: u32, ids: DevicePtr) -> Result<()> {
        if let Some(sp) = &m.split {
            return self.raw_split(stream, m, sp, x, x_stride, y, slots, ids);
        }
        if m.tc_head {
            return self.raw_head_tc(stream, m, x, x_stride, y, slots);
        }
        let (rq, ra) = m.ty.row_bytes(m.k);
        let (mut pq, mut pa, mut px, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x, y);
        let (mut n, mut k) = (m.n, m.k);
        let (mut mq, mut ma) = ((rq * m.n as usize) as u64, (ra * m.n as usize) as u64);
        let mut xs = x_stride;
        let mut pid = ids;
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut nm = m.n_mats;
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut px),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut ma),
            param(&mut xs),
            param(&mut pid),
            param(&mut psc),
            param(&mut nm),
        ];
        // Short, wide F32 / BF16 matrices: one block per row instead of one warp (not when launch-invariant).
        let rowblock = !self.launch_invariant && matches!(m.ty, GemvType::F32 | GemvType::Bf16) && m.n * slots < 2048 && m.k >= 1024;
        if !rowblock && matches!(m.ty, GemvType::Bf16 | GemvType::Q8_0) && m.n_mats == 1 && slots > 1 && self.shared_rows > 1 && m.n >= self.shared_min_n {
            return self.raw_shared(stream, m, x, x_stride, y, slots);
        }
        let (f, cfg) = if rowblock {
            (&self.rb[m.ty.idx()], LaunchConfig { grid: (m.n, slots, 1), block: (256, 1, 1), shared_mem_bytes: 0 })
        } else {
            let w = Self::ROWS_PER_BLOCK;
            let f = if m.ty == GemvType::Q8_0 && m.q6 { &self.f_q6 } else { &self.f[m.ty.idx()] };
            (f, LaunchConfig { grid: (m.n.div_ceil(w), slots, 1), block: (32 * w, 1, 1), shared_mem_bytes: 0 })
        };
        // SAFETY: params match gemv.cu (both entry kinds share one signature); plane sizes
        // validated at upload and x/y sizes by the callers via `check`; device ids are clamped
        // to n_mats - 1 inside the kernel.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// L1 (v3.0.427): `astral_gemv_nvfp4_tc` over `slots` slots, 8 a launch (one mma column each, so a slot's bits do not
    /// depend on the grouping).
    fn raw_head_tc(&self, stream: &Stream, m: &GemvMatrix, x: DevicePtr, x_stride: u32, y: DevicePtr, slots: u32) -> Result<()> {
        if !x_stride.is_multiple_of(2) || !x.is_multiple_of(8) {
            return Err(invalid(format!("gemv nvfp4 tc: activations at {x:#x}, stride {x_stride} (float pairs, 8-byte aligned)")));
        }
        let cfg = LaunchConfig { grid: (m.n.div_ceil(16).div_ceil(32), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        let mut s0 = 0u32;
        while s0 < slots {
            let sl = (slots - s0).min(8);
            let (mut pq, mut pa) = (m.qs.device_ptr(), m.aux.device_ptr());
            let (mut px, mut py) = (x + u64::from(s0) * u64::from(x_stride) * 4, y + u64::from(s0) * u64::from(m.n) * 4);
            let (mut n, mut k, mut xs, mut ns) = (m.n, m.k, x_stride, sl);
            let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
            let mut params = [param(&mut pq), param(&mut pa), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut ns), param(&mut psc)];
            // SAFETY: params match astral_gemv_nvfp4_tc in gemv.cu; the tile planes were sized by upload_head_tc for n and k,
            // x / y by the callers via `check` (slots rows of x_stride and of n), and each launch covers slots s0 .. s0 + sl.
            unsafe { self.head_tc.launch(cfg, stream, &mut params)? };
            s0 += sl;
        }
        Ok(())
    }

    /// L1 (v3.0.428): a [`SplitHead`] launch, groups of up to 8 tokens: the Q8_0 rows and the NVFP4 rows each through
    /// [`Gemv::raw`] (the kernels any Q8_0 or tensor-core NVFP4 matrix of those rows runs), then the scatter to the token order.
    #[allow(clippy::too_many_arguments)]
    fn raw_split(&self, stream: &Stream, m: &GemvMatrix, sp: &SplitHead, x: DevicePtr, x_stride: u32, y: DevicePtr, slots: u32, ids: DevicePtr) -> Result<()> {
        let (na, nb) = (sp.q8.n, sp.nv.n);
        let mut s0 = 0u32;
        while s0 < slots {
            let sl = (slots - s0).min(SPLIT_SLOTS);
            let px = x + u64::from(s0) * u64::from(x_stride) * 4;
            let pid = if ids == 0 { 0 } else { ids + u64::from(s0) * 4 };
            self.raw(stream, &sp.q8, px, x_stride, sp.ya.device_ptr(), sl, pid)?;
            self.raw(stream, &sp.nv, px, x_stride, sp.yb.device_ptr(), sl, pid)?;
            let cfg = LaunchConfig { grid: ((na + nb).div_ceil(256), sl, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
            let (mut pa, mut pb, mut pm, mut py) = (sp.ya.device_ptr(), sp.yb.device_ptr(), sp.map.device_ptr(), y + u64::from(s0) * u64::from(m.n) * 4);
            let (mut a, mut b, mut v) = (na, nb, m.n);
            let mut params = [param(&mut pa), param(&mut a), param(&mut pb), param(&mut b), param(&mut pm), param(&mut py), param(&mut v)];
            // SAFETY: params match astral_gemv_head_scatter in gemv.cu: ya / yb hold SPLIT_SLOTS rows of na / nb (sl <= SPLIT_SLOTS),
            // map na + nb token ids below m.n (upload_head_split), y the callers' sl rows of m.n from slot s0 (`check`).
            unsafe { self.head_scatter.launch(cfg, stream, &mut params)? };
            s0 += sl;
        }
        Ok(())
    }

    /// The shared-matrix kernel (gemv.cu `astral_gemv_bf16_x{2,4,8}`, Q4-17a2 `astral_gemv_q8_0_x{2,4,8}`): B =
    /// `shared_rows`, or the next power of two at or above `slots` when that is smaller; the last group of slots is
    /// masked in the kernel.
    fn raw_shared(&self, stream: &Stream, m: &GemvMatrix, x: DevicePtr, x_stride: u32, y: DevicePtr, slots: u32) -> Result<()> {
        let b = self.shared_rows.min(slots.next_power_of_two());
        let i = b.trailing_zeros() as usize - 1;
        let (mut pq, mut pa, mut px, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x, y);
        let (mut n, mut k, mut xs, mut sl) = (m.n, m.k, x_stride, slots);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let cfg = LaunchConfig { grid: (m.n.div_ceil(Self::ROWS_PER_BLOCK), slots.div_ceil(b), 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        if m.ty == GemvType::Q8_0 {
            let mut params = [param(&mut pq), param(&mut pa), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut sl), param(&mut psc)];
            if self.q8_rows > 1 && m.n >= self.q8_rows_min_n {
                let r = self.q8_rows;
                let cfg = LaunchConfig { grid: (m.n.div_ceil(Self::ROWS_PER_BLOCK * r), slots.div_ceil(b), 1), ..cfg };
                let fr = if m.q6 { &self.shared_q6_r[(r / 4) as usize][i] } else { &self.shared_q8_r[(r / 4) as usize][i] };
                // SAFETY: params match GEMV_Q8_SHARED_R_ENTRY (the same list as GEMV_Q8_SHARED_ENTRY; GEMV_Q6_SHARED_R_ENTRY for a
                // six-bit matrix, whose packed rows upload_q6 sized); rows past n are clamped and not stored by the kernel.
                return unsafe { fr.launch(cfg, stream, &mut params) };
            }
            let fs = if m.q6 { &self.shared_q6[i] } else { &self.shared_q8[i] };
            // SAFETY: params match GEMV_Q8_SHARED_ENTRY in gemv.cu (GEMV_Q6_SHARED_ENTRY for a six-bit matrix); plane sizes
            // validated at upload, x / y by the callers via `check`; n_mats == 1, so every slot reads matrix 0.
            return unsafe { fs.launch(cfg, stream, &mut params) };
        }
        let mut params = [param(&mut pq), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut sl), param(&mut psc)];
        // SAFETY: params match GEMV_SHARED_ENTRY in gemv.cu; the plane sizes were validated at upload and x / y by
        // the callers via `check`; n_mats == 1, so every slot reads matrix 0 (as the clamped ids of `raw` would).
        unsafe { self.shared[i].launch(cfg, stream, &mut params) }
    }

    pub fn set_launch_invariant(&mut self, on: bool) {
        self.launch_invariant = on;
    }

    /// L1 (v3.0.425): whether [`Gemv::launch_ids`] of the BF16 matrix `m` over `slots` slots takes the warp-a-row kernel
    /// (`astral_gemv_bf16`: one sum per row in one order), whose bits
    /// [`crate::qwen4::Qwen4Ops::router_fused`] reproduces; not the block-a-row or shared-rows kernels.
    pub fn bf16_warp_rows(&self, m: &GemvMatrix, slots: u32) -> bool {
        let rowblock = !self.launch_invariant && m.n * slots < 2048 && m.k >= 1024;
        let shared = m.n_mats == 1 && slots > 1 && self.shared_rows > 1 && m.n >= self.shared_min_n;
        m.ty == GemvType::Bf16 && !rowblock && !shared
    }

    /// `y[s] = W_s x_s` for every matrix `s < m.n_mats` (`x_stride = 0` shares one `x`).
    pub fn launch(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>) -> Result<()> {
        Self::check(m, x.dlen(), x_stride, y.dlen(), m.n_mats)?;
        self.raw(stream, m, x.dptr(), x_stride, y.dptr(), m.n_mats, 0)
    }

    /// `y[s] = W_{ids[s]} x_s` for `s < ids.len()` (MoE: the selected experts). Ids outside
    /// `0..n_mats` are clamped on the device.
    pub fn launch_ids(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>, ids: &impl Dev<i32>) -> Result<()> {
        let slots = ids.dlen() as u32;
        Self::check(m, x.dlen(), x_stride, y.dlen(), slots)?;
        if self.iq_mrx && m.ty.iq_block_bytes().is_some() && (1..=64).contains(&slots) {
            return self.raw_mrx(stream, m, x.dptr(), x_stride, y.dptr(), slots, ids.dptr());
        }
        self.raw(stream, m, x.dptr(), x_stride, y.dptr(), slots, ids.dptr())
    }

    /// L1 (v3.0.421): an IQ launch of 1 to 64 slots on `astral_gemv_<iq>_mrx{0,1,2}` (2 rows a warp up to 16 slots, 4 above);
    /// the bits of [`Gemv::raw`]'s `astral_gemv_<iq>`, slots of one expert sharing each block decode.
    #[allow(clippy::too_many_arguments)]
    fn raw_mrx(&self, stream: &Stream, m: &GemvMatrix, x: DevicePtr, x_stride: u32, y: DevicePtr, slots: u32, ids: DevicePtr) -> Result<()> {
        let v = usize::from(slots > 8) + usize::from(slots > 16);
        let f = &self.grouped_iq_mrx[m.ty.idx() - GemvType::Iq1M.idx()][v];
        let rows = if v == 2 { 4 } else { 2 };
        let (rq, ra) = m.ty.row_bytes(m.k);
        let (mut pq, mut pa, mut px, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x, y);
        let (mut n, mut k, mut xs, mut pid, mut nm, mut sl) = (m.n, m.k, x_stride, ids, m.n_mats, slots);
        let (mut mq, mut ma) = ((rq * m.n as usize) as u64, (ra * m.n as usize) as u64);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut px),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut ma),
            param(&mut xs),
            param(&mut pid),
            param(&mut psc),
            param(&mut nm),
            param(&mut sl),
        ];
        let cfg = LaunchConfig { grid: (m.n.div_ceil(Self::ROWS_PER_BLOCK * rows), slots, 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match GEMV_IQ_MRX_ENTRY in gemv.cu (the astral_gemv_<iq>_grouped list); plane sizes were validated at
        // upload and x / y by the callers via `check`; slots <= 64 (two ballots), device ids clamped to n_mats - 1 in the kernel.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// L1 (v3.0.425, B class, `ASTRAL_Q4_IQ_DQ=1`): an IQ3_XXS / IQ3_S / IQ4_XS / Q4_K launch of 1 to 64 slots with int8 activations
    /// (`astral_gemv_<iq>_dq`): slot `s` reads quantised row `s / xdiv` of `x` ([`Gemv::quantize`] or a SwiGLU that quantises;
    /// `x.k == m.k`). Not the bits of [`Gemv::launch_ids`]: the activations' int8 rounding, as the prefill int8 kernels.
    pub fn launch_ids_dq(&self, stream: &Stream, m: &GemvMatrix, x: &QAct, xdiv: u32, y: &mut impl DevMut<f32>, ids: &impl Dev<i32>) -> Result<()> {
        let slots = ids.dlen() as u32;
        let fi = match m.ty {
            GemvType::Iq3Xxs => 0,
            GemvType::Iq3S => 1,
            GemvType::Iq4Xs => 2,
            GemvType::Q4K => 3,
            t => return Err(invalid(format!("launch_ids_dq: {t:?} has no int8-activation GEMV"))),
        };
        if !(1..=64).contains(&slots) || xdiv == 0 || x.k != m.k || x.slots == 0 || (slots - 1) / xdiv >= x.slots {
            return Err(invalid(format!("launch_ids_dq: {slots} slots, xdiv {xdiv}, x holds {} rows of {} (matrix k {})", x.slots, x.k, m.k)));
        }
        if y.dlen() < slots as usize * m.n as usize {
            return Err(invalid(format!("launch_ids_dq: y has {} values, need {}", y.dlen(), slots as usize * m.n as usize)));
        }
        let (rq, _) = m.ty.row_bytes(m.k);
        let (xq, xd) = x.planes();
        let (mut pq, mut pxq, mut pxd, mut py) = (m.qs.device_ptr(), xq, xd, y.dptr());
        let (mut n, mut k, mut mq, mut xv, mut pid, mut nm, mut sl) = (m.n, m.k, (rq * m.n as usize) as u64, xdiv, ids.dptr(), m.n_mats, slots);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut pxs = x.sum_plane();
        let mut params = [
            param(&mut pq),
            param(&mut pxq),
            param(&mut pxd),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut xv),
            param(&mut pid),
            param(&mut psc),
            param(&mut nm),
            param(&mut sl),
            param(&mut pxs),
        ];
        // L4 (v3.0.436): IQ3_S under ASTRAL_Q4_IQ_DQ3, by window 41: gate_up-like (k >= 1024) a at 9..=32 slots, b above, the dq
        // kernel up to 8; down-like (k < 1024) a at 9..=16 slots, c otherwise. a / b: 16 rows a block, c: 32 (n must divide).
        let v3 = if fi == 1 && self.iq_dq3 && m.k.is_multiple_of(512) {
            match (m.k >= 1024, slots) {
                (true, 0..=8) => None,
                (true, 9..=32) | (false, 9..=16) => Some((0usize, 16u32)),
                (true, _) => Some((1, 16)),
                (false, _) => Some((2, 32)),
            }
            .filter(|&(_, rows)| m.n.is_multiple_of(rows))
        } else {
            None
        };
        if let Some((vi, rows)) = v3 {
            let cfg = LaunchConfig { grid: (m.n / rows, slots, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: params[..12] match GEMV_IQ3_DQ3_ENTRY in gemv.cu (the GEMV_IQ_DQ_ENTRY list); as below, and n % rows == 0, k % 512
            // == 0 (the kernels' grid has no partial blocks and each lane's 32-unit steps cover whole pairs of IQ3_S blocks).
            return unsafe { self.dq3_iq3s[vi].launch(cfg, stream, &mut params[..12]) };
        }
        let cfg = LaunchConfig { grid: (m.n.div_ceil(Self::ROWS_PER_BLOCK * 2), slots, 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let n_params = if fi == 3 { 13 } else { 12 };
        // SAFETY: params[..n_params] match GEMV_IQ_DQ_ENTRY (12 params) or astral_gemv_q4_k_dq (13 params, with optional xs sum plane) in
        // gemv.cu; the weight planes were validated at upload, x holds the rows the slots read ((slots - 1) / xdiv < x.slots, k values,
        // k / 32 scales, and k / 16 sums when allocated) and y slots x n values; slots <= 64 (two ballots), device ids clamped to n_mats - 1.
        unsafe { self.dq_iq[fi].launch(cfg, stream, &mut params[..n_params]) }
    }

    /// Q4-14b: [`Gemv::launch_ids`] for an NVFP4 launch of 2 to 64 slots (a verify): the slots that chose the same
    /// expert share each weight load (gemv.cu `astral_gemv_nvfp4_grouped`), and every output keeps the bits of
    /// `launch_ids`. Other launches, or with [`Gemv::set_moe_group`] off, take `launch_ids`.
    pub fn launch_ids_grouped(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>, ids: &impl Dev<i32>) -> Result<()> {
        let slots = ids.dlen() as u32;
        let fg = match m.ty {
            GemvType::Nvfp4 if m.plain_rows() => &self.grouped,
            t if t.iq_block_bytes().is_some() => &self.grouped_iq[t.idx() - GemvType::Iq1M.idx()],
            _ => return self.launch_ids(stream, m, x, x_stride, y, ids),
        };
        if !self.moe_group || !(2..=64).contains(&slots) {
            return self.launch_ids(stream, m, x, x_stride, y, ids);
        }
        Self::check(m, x.dlen(), x_stride, y.dlen(), slots)?;
        if self.iq_mrx && m.ty.iq_block_bytes().is_some() {
            return self.raw_mrx(stream, m, x.dptr(), x_stride, y.dptr(), slots, ids.dptr());
        }
        let (rq, ra) = m.ty.row_bytes(m.k);
        let (mut pq, mut pa, mut px, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x.dptr(), y.dptr());
        let (mut n, mut k, mut xs, mut pid, mut nm, mut sl) = (m.n, m.k, x_stride, ids.dptr(), m.n_mats, slots);
        let (mut mq, mut ma) = ((rq * m.n as usize) as u64, (ra * m.n as usize) as u64);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut px),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut ma),
            param(&mut xs),
            param(&mut pid),
            param(&mut psc),
            param(&mut nm),
            param(&mut sl),
        ];
        let cfg = LaunchConfig { grid: (m.n.div_ceil(Self::ROWS_PER_BLOCK), slots, 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_gemv_nvfp4_grouped in gemv.cu; plane sizes were validated at upload and x / y
        // by `check`; slots <= 64 (two ballots), and device ids are clamped to n_mats - 1 inside the kernel.
        unsafe { fg.launch(cfg, stream, &mut params) }
    }

    /// [`Gemv::launch_ids`] with host ids, range-checked then uploaded (tests).
    pub fn launch_ids_checked(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>, ids: &[i32]) -> Result<()> {
        if ids.iter().any(|&e| e < 0 || e as u32 >= m.n_mats) {
            return Err(invalid(format!("gemv: expert id out of range 0..{}", m.n_mats)));
        }
        let ctx = m.qs.context().clone();
        let dids = DeviceBuffer::from_slice(&ctx, ids)?;
        let r = self.launch_ids(stream, m, x, x_stride, y, &dids);
        stream.synchronize()?; // `dids` is freed on return; the kernel must have read it
        r
    }
}
