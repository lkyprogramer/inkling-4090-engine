// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Grouped GEMMs over work items: routed experts and the prefill of dense layers.

use super::*;

/// Activation plane for the 64-row kernels that share the split-K launch and reduction.
enum Mma64Input {
    IqS8(usize),
    F16(DevicePtr),
}

impl Gemv {
    /// Q4-21: [`Gemv::launch_tf32`] of a BF16 plane held outside a [`GemvMatrix`] (`w`: `n` rows of `k`), the same kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tf32_bf16(&self, stream: &Stream, w: &impl Dev<u16>, n: u32, k: u32, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>, rows: u32) -> Result<()> {
        if n == 0 || rows == 0 || !k.is_multiple_of(32) || !x_stride.is_multiple_of(4) || x_stride < k || x.dptr() % 16 != 0 || w.dptr() % 16 != 0 {
            return Err(invalid(format!("gemm tf32 bf16 plane: n {n} k {k}, x stride {x_stride}, {rows} rows")));
        }
        if w.dlen() < n as usize * k as usize || x.dlen() < (rows as usize - 1) * x_stride as usize + k as usize || y.dlen() < rows as usize * n as usize {
            return Err(invalid(format!("gemm tf32 bf16 plane: buffers w {} x {} y {} for n {n} k {k} rows {rows}", w.dlen(), x.dlen(), y.dlen())));
        }
        let (mut pq, mut px, mut py, mut nn, mut kk, mut xs, mut t, mut psc) = (w.dptr(), x.dptr(), y.dptr(), n, k, x_stride, rows, 0u64);
        let big = n.div_ceil(64) * rows.div_ceil(64) >= 256;
        let tile = if big { 64 } else { 32 };
        let cfg = LaunchConfig { grid: (n.div_ceil(tile), rows.div_ceil(tile), 1), block: (128, 1, 1), shared_mem_bytes: 0 };
        let f = if big { &self.tf32 } else { &self.tf32_s };
        let mut params = [param(&mut pq), param(&mut px), param(&mut py), param(&mut nn), param(&mut kk), param(&mut xs), param(&mut t), param(&mut psc)];
        // SAFETY: params match both GEMM_TF32_ENTRY kernels in gemv.cu (no matrix scale); w holds n rows of k BF16 values and x / y
        // were checked above; k % 32 == 0, x_stride % 4 == 0 and the 16-byte alignment of x and w keep every cp.async in bounds
        // and aligned, and rows past `rows` or n are zero-filled, not read.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// Q4-14d: [`Gemv::launch_mma`] work items for the routed slots that [`Gemv::sort_slots`] sorted: items of up to
    /// [`MMA_TOKENS`] slots of one expert, padded with empty ones, and `idx` (the sorted slots, its `xidx` and `yidx`).
    /// Returns the item count to launch with.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mma_items(&self, stream: &Stream, order: &impl Dev<i32>, start: &impl Dev<i32>, slots: u32, n_mats: u32, items: &mut DeviceBuffer<u32>, idx: &mut DeviceBuffer<u32>) -> Result<u32> {
        self.moe_mma_items_tok(stream, order, start, slots, n_mats, items, idx, MMA_TOKENS as u32)
    }

    /// [`Gemv::moe_mma_items`] with items of up to `tok` slots ([`Gemv::iq_s8_tok`]).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mma_items_tok(
        &self,
        stream: &Stream,
        order: &impl Dev<i32>,
        start: &impl Dev<i32>,
        slots: u32,
        n_mats: u32,
        items: &mut DeviceBuffer<u32>,
        idx: &mut DeviceBuffer<u32>,
        tok: u32,
    ) -> Result<u32> {
        if tok != MMA_TOKENS as u32 && tok != 128 && tok != 256 {
            return Err(invalid(format!("moe mma items: {tok} tokens per item")));
        }
        let max_items = n_mats + slots.div_ceil(tok);
        if slots == 0 || n_mats == 0 || n_mats > 1024 || order.dlen() < slots as usize || start.dlen() <= n_mats as usize || items.len() < 3 * max_items as usize || idx.len() < slots as usize {
            return Err(invalid(format!("moe mma items: {slots} slots, {n_mats} experts, items {}, idx {}", items.len(), idx.len())));
        }
        let (mut po, mut ps, mut sl, mut nm, mut mi, mut pi, mut px, mut tk) = (order.dptr(), start.dptr(), slots, n_mats, max_items, items.device_ptr(), idx.device_ptr(), tok);
        let mut params = [param(&mut po), param(&mut ps), param(&mut sl), param(&mut nm), param(&mut mi), param(&mut pi), param(&mut px), param(&mut tk)];
        let cfg = LaunchConfig { grid: (1, 1, 1), block: (1024, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_moe_mma_items in gemv.cu; start holds n_mats + 1 entries, order and idx `slots`,
        // items 3 * max_items words (checked above); the kernel clamps the slots and writes at most max_items items.
        unsafe { self.mma_items.launch(cfg, stream, &mut params) }?;
        Ok(max_items)
    }

    /// Q4-14c: the slots of `ids` sorted by (clamped) expert for [`Gemv::launch_sorted`]: `order[start[e]..start[e + 1]]`
    /// lists the slots of expert `e` (gemv.cu `astral_moe_sort_slots`, one block).
    pub fn sort_slots(&self, stream: &Stream, ids: &impl Dev<i32>, n_mats: u32, order: &mut impl DevMut<i32>, start: &mut impl DevMut<i32>) -> Result<()> {
        let slots = ids.dlen();
        if slots == 0 || n_mats == 0 || n_mats > 1024 || order.dlen() < slots || start.dlen() <= n_mats as usize {
            return Err(invalid(format!("moe sort: {slots} slots, {n_mats} experts, order {}, start {}", order.dlen(), start.dlen())));
        }
        let (mut pi, mut sl, mut nm, mut po, mut ps) = (ids.dptr(), slots as u32, n_mats, order.dptr(), start.dptr());
        let mut params = [param(&mut pi), param(&mut sl), param(&mut nm), param(&mut po), param(&mut ps)];
        let cfg = LaunchConfig { grid: (1, 1, 1), block: (1024, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_moe_sort_slots in gemv.cu; ids holds `slots` values, order `slots` and start
        // n_mats + 1 (checked above); expert ids are clamped to n_mats - 1 inside the kernel.
        unsafe { self.sort_slots.launch(cfg, stream, &mut params) }
    }

    /// Q4-14c: [`Gemv::launch_ids`] for an NVFP4 launch whose slots [`Gemv::sort_slots`] sorted by expert (a prefill):
    /// block (x, e) computes every slot of expert `e` and reads each weight row once per four slots (gemv.cu
    /// `astral_gemv_nvfp4_sorted`). Every output keeps the bits of `launch_ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_sorted(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<f32>, x_stride: u32, y: &mut impl DevMut<f32>, order: &impl Dev<i32>, start: &impl Dev<i32>, slots: u32) -> Result<()> {
        let fs = match m.ty {
            GemvType::Nvfp4 if m.plain_rows() => &self.sorted,
            t if t.iq_block_bytes().is_some() => &self.sorted_iq[t.idx() - GemvType::Iq1M.idx()],
            _ => return Err(invalid(format!("gemv sorted: {:?} has no sorted kernel", m.ty))),
        };
        if slots == 0 || order.dlen() < slots as usize || start.dlen() <= m.n_mats as usize {
            return Err(invalid(format!("gemv sorted: {:?}, {slots} slots, order {}, start {}", m.ty, order.dlen(), start.dlen())));
        }
        Self::check(m, x.dlen(), x_stride, y.dlen(), slots)?;
        let (rq, ra) = m.ty.row_bytes(m.k);
        let (mut pq, mut pa, mut px, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x.dptr(), y.dptr());
        let (mut n, mut k, mut xs, mut po, mut ps, mut sl) = (m.n, m.k, x_stride, order.dptr(), start.dptr(), slots);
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
            param(&mut po),
            param(&mut ps),
            param(&mut psc),
            param(&mut sl),
        ];
        let cfg = LaunchConfig { grid: (m.n.div_ceil(Self::ROWS_PER_BLOCK), m.n_mats, 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_gemv_nvfp4_sorted in gemv.cu; plane sizes were validated at upload and x / y by
        // `check`; start holds n_mats + 1 entries and order `slots`, and the kernel clamps both to the launch's slots.
        unsafe { fs.launch(cfg, stream, &mut params) }
    }

    /// Reserves `floats` of device memory for deterministic split-K in [`Gemv::launch_mma`]. With it,
    /// each K split stores its own partial sums and a second kernel adds them in a fixed order, so
    /// prefill results are bit-reproducible run to run; without it the splits add into `y`
    /// atomically, whose rounding depends on the order the blocks finish. When a launch needs more
    /// than the workspace holds it uses fewer splits (a choice that depends only on the shape).
    /// Launches that use the workspace must not run concurrently on different streams.
    pub fn reserve_split_workspace(&mut self, ctx: &std::sync::Arc<astral_gpu::Context>, floats: usize) -> Result<()> {
        self.split_ws = Some(astral_gpu::DeviceBuffer::zeroed(ctx, floats)?);
        Ok(())
    }

    /// Quantise `slots` vectors of `out.k` values (row `s` at `x[s * x_stride]`) into `out`: int8
    /// values and per-32 scales, and the f16 copy when `out` keeps one ([`QAct::with_f16`]).
    pub fn quantize(&self, stream: &Stream, x: &impl Dev<f32>, x_stride: u32, slots: u32, out: &mut QAct) -> Result<()> {
        if slots == 0 || slots > out.max_slots {
            return Err(invalid(format!("quantize: {slots} slots, buffer holds {}", out.max_slots)));
        }
        let need = (slots as usize - 1) * x_stride as usize + out.k as usize;
        if x.dlen() < need {
            return Err(invalid(format!("quantize: x has {} values, need {need}", x.dlen())));
        }
        let total = slots * out.k / 32;
        let (mut pq, mut pd, mut ph) = out.planes_for(slots)?;
        let mut psum = out.sum_plane();
        let (mut px, mut k, mut xs, mut tb) = (x.dptr(), out.k, x_stride, total);
        let mut p = [param(&mut px), param(&mut pq), param(&mut pd), param(&mut ph), param(&mut psum), param(&mut k), param(&mut xs), param(&mut tb)];
        let cfg = LaunchConfig { grid: (total.div_ceil(8), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_quantize_x_q8; x and the output planes (f16 and sum planes,
        // when allocated: max_slots rows of k and k / 16) were size-checked.
        unsafe { self.quant.launch(cfg, stream, &mut p) }
    }

    /// Grouped int8 GEMM (prefill): for each of the first `n_items` items in `items` (words from
    /// [`QItem::words`]), `y[yi[b]] = W_e x[xi[b]]`. `x` holds `x_rows` quantised rows; `y` has
    /// `y_rows` rows of `m.n`. Indices are clamped on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_items(&self, stream: &Stream, m: &GemvMatrix, x: &QAct, x_rows: u32, y: &mut dyn DevMut<f32>, y_rows: u32, items: &DeviceBuffer<u32>, n_items: u32) -> Result<()> {
        let fi = match m.ty {
            GemvType::Q8_0 => 0,
            GemvType::Nvfp4 => 1,
            t => return Err(invalid(format!("launch_items: {t:?} has no int8-activation kernel"))),
        };
        self.launch_items_with(&self.items[fi], Self::ROWS_PER_BLOCK, stream, m, x, x_rows, y, y_rows, items, n_items)
    }

    /// K25: [`Gemv::launch_items`] for NVFP4 items of at most one row each (decode: one token,
    /// each routed expert once). Same per-row arithmetic and output; only the first row of an
    /// item is computed, so callers must not pass items with more rows.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_items1(&self, stream: &Stream, m: &GemvMatrix, x: &QAct, x_rows: u32, y: &mut dyn DevMut<f32>, y_rows: u32, items: &DeviceBuffer<u32>, n_items: u32) -> Result<()> {
        if m.ty != GemvType::Nvfp4 {
            return Err(invalid(format!("launch_items1: {:?} is not NVFP4", m.ty)));
        }
        self.launch_items_with(&self.items1, ITEMS1_WARPS, stream, m, x, x_rows, y, y_rows, items, n_items)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_items_with(
        &self,
        f: &Function,
        warps: u32,
        stream: &Stream,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        y: &mut dyn DevMut<f32>,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
    ) -> Result<()> {
        if n_items == 0 || x_rows == 0 || y_rows == 0 || m.k != x.k || x_rows > x.max_slots || m.q6 || !m.plain_rows() {
            return Err(invalid(format!("launch_items: {n_items} items, {x_rows} rows of k {} for a k {} matrix (six-bit {}, plain rows {})", x.k, m.k, m.q6, m.plain_rows())));
        }
        if items.len() < n_items as usize * QItem::WORDS || y.dlen() < y_rows as usize * m.n as usize {
            return Err(invalid("launch_items: items or y too small".into()));
        }
        let (rq, ra) = m.ty.row_bytes(m.k);
        let (mut pq, mut pa, mut px, mut pd, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x.q.device_ptr(), x.d.device_ptr(), y.dptr());
        let (mut n, mut k) = (m.n, m.k);
        let (mut mq, mut ma) = ((rq * m.n as usize) as u64, (ra * m.n as usize) as u64);
        let (mut pi, mut xr, mut yr) = (items.device_ptr(), x_rows, y_rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut nm = m.n_mats;
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut px),
            param(&mut pd),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut ma),
            param(&mut pi),
            param(&mut xr),
            param(&mut yr),
            param(&mut psc),
            param(&mut nm),
        ];
        let rows = warps * Self::q_rows_per_warp(m.ty);
        let cfg = LaunchConfig { grid: (m.n.div_ceil(rows), n_items, 1), block: (32 * warps, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match GEMM_ITEMS_ENTRY / astral_gemm_nvfp4_items1 in gemv.cu; planes
        // validated at upload, the item words cover n_items, y covers y_rows, and the kernel
        // clamps every index.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// Validates shared grouped MMA counts, work-list lengths (and optional `y` length),
    /// and extracts common device pointers, matrix byte strides, and scalar launch arguments.
    #[allow(clippy::too_many_arguments)]
    fn mma_work(
        what: &str,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
        xidx: &DeviceBuffer<u32>,
        yidx: &DeviceBuffer<u32>,
        idx_len: u32,
        y_len: Option<usize>,
        extra_ok: bool,
        count_err: impl FnOnce() -> String,
        small_suffix: &str,
    ) -> Result<MmaWorkPtrs> {
        if !extra_ok || n_items == 0 || x_rows == 0 || y_rows == 0 || idx_len == 0 || m.k != x.k || x_rows > x.max_slots {
            return Err(invalid(count_err()));
        }
        if items.len() < 3 * n_items as usize || xidx.len() < idx_len as usize || yidx.len() < idx_len as usize || y_len.is_some_and(|len| len < y_rows as usize * m.n as usize) {
            return Err(invalid(format!("{what}: {small_suffix}")));
        }
        let (rq, ra) = m.ty.row_bytes(m.k);
        Ok(MmaWorkPtrs {
            mq: (rq * m.n as usize) as u64,
            ma: (ra * m.n as usize) as u64,
            pi: items.device_ptr(),
            pxi: xidx.device_ptr(),
            pyi: yidx.device_ptr(),
            il: idx_len,
            xr: x_rows,
            yr: y_rows,
            psc: m.mat_scale.as_ref().map_or(0, |b| b.device_ptr()),
            nm: m.n_mats,
        })
    }

    /// Q4-21 (`ASTRAL_Q4_IQ_SWQ=1`): [`Gemv::launch_mma`] of an IQ gate_up matrix (`[gate I | up I]` rows) followed by SwiGLU and
    /// the per-32 quantisation of `astral_qw_swiglu_q8` into `out` (`y_rows` vectors of I), in one kernel without the f32 rows: the
    /// same bits. Only where `launch_mma` takes the 8-warp raw-block int8 kernel without split K; returns false, launching
    /// nothing, otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mma_swq(
        &self,
        stream: &Stream,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        out: &mut QAct,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
        xidx: &DeviceBuffer<u32>,
        yidx: &DeviceBuffer<u32>,
        idx_len: u32,
    ) -> Result<bool> {
        let Some(si) = self.iq_s8_index(m) else { return Ok(false) };
        let units = m.n / 2;
        let blocks = (m.n / 64) * n_items;
        let one_split = blocks >= 256 || astral_core::settings::var_os("ASTRAL_NO_SPLITK").is_some();
        if !(self.iq_s8_policy.t128 && self.iq_s8_policy.raw && self.iq_w8) || !one_split || !m.n.is_multiple_of(64) || !units.is_multiple_of(32) || out.k != units {
            return Ok(false);
        }
        let err = || format!("launch_mma_swq: {n_items} items, {x_rows} rows, n {} k {} (activations k {})", m.n, m.k, x.k);
        let mut w = Self::mma_work("launch_mma_swq", m, x, x_rows, y_rows, items, n_items, xidx, yidx, idx_len, None, m.k.is_multiple_of(256), err, "work lists")?;
        let (mut pq8, mut pd8, mut ph8) = out.planes_for(y_rows)?;
        let (mut pq, mut px, mut pd, mut n, mut k) = (m.qs.device_ptr(), x.q.device_ptr(), x.d.device_ptr(), m.n, m.k);
        let mut params = [
            param(&mut pq),
            param(&mut px),
            param(&mut pd),
            param(&mut n),
            param(&mut k),
            param(&mut w.mq),
            param(&mut w.pi),
            param(&mut w.pxi),
            param(&mut w.pyi),
            param(&mut w.il),
            param(&mut w.xr),
            param(&mut w.yr),
            param(&mut w.psc),
            param(&mut w.nm),
            param(&mut pq8),
            param(&mut pd8),
            param(&mut ph8),
        ];
        let cfg = LaunchConfig { grid: (m.n / 64, n_items, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match GEMM_IQ_S8_ENTRY_S; the IQ plane was validated at upload (k / 256 blocks per row, padded for the raw
        // copies), the activations hold max_slots >= x_rows rows of k, the work lists cover n_items / idx_len, `out` holds y_rows
        // vectors of n / 2 (planes_for), and the kernel clamps every index; n % 64, (n / 2) % 32 and k % 256 checked.
        // The kernel reads only x.q and x.d, and writes out.h only when its pointer is non-null.
        unsafe { self.iq_s8_t128s_fn[si].launch(cfg, stream, &mut params) }?;
        Ok(true)
    }

    /// Tensor-core grouped GEMM (prefill): `y[yidx[j]] = W_e x[xidx[j]]` for the tokens `j` of
    /// each of `n_items` items (device copies of an [`MmaWork`]: `items` 3 words per item,
    /// `xidx` / `yidx` of `idx_len`). Needs `m.n % 16 == 0`. Indices are clamped on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mma(
        &self,
        stream: &Stream,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        y: &mut dyn DevMut<f32>,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
        xidx: &DeviceBuffer<u32>,
        yidx: &DeviceBuffer<u32>,
        idx_len: u32,
    ) -> Result<()> {
        let fi = match m.ty {
            GemvType::Q8_0 => 0,
            GemvType::Nvfp4 => 1,
            t if t.iq_block_bytes().is_some() => 2 + t.idx() - GemvType::Iq1M.idx(),
            t => return Err(invalid(format!("launch_mma: {t:?} has no tensor-core kernel"))),
        };
        if m.q6 || !m.plain_rows() {
            return Err(invalid("launch_mma: a six-bit matrix or an LM head in parts or tiles".into()));
        }
        // Select the input before split-K can zero y. Only Q8_0 and NVFP4 have a generic int8 fallback.
        let input = match (self.iq_s8_index(m), x.h.as_ref()) {
            (Some(si), _) => Some(Mma64Input::IqS8(si)),
            _ if m.ty == GemvType::Q4K => return Err(invalid(format!("launch_mma: Q4_K needs the int8 raw-block kernels and n % 64 == 0 (n {} k {})", m.n, m.k))),
            (_, Some(h)) if m.n.is_multiple_of(64) && (fi >= 2 || (m.k.is_multiple_of(64) && astral_core::settings::var_os("ASTRAL_MMA_INT8").is_none())) => Some(Mma64Input::F16(h.device_ptr())),
            _ if fi >= 2 => return Err(invalid(format!("launch_mma: {:?} outside IQ S8 needs f16 activations and n % 64 == 0 (n {} k {})", m.ty, m.n, m.k))),
            _ => None,
        };
        let err = || format!("launch_mma: {n_items} items, {x_rows} rows, n {} k {} (activations k {})", m.n, m.k, x.k);
        let mut w = Self::mma_work("launch_mma", m, x, x_rows, y_rows, items, n_items, xidx, yidx, idx_len, Some(y.dlen()), m.n.is_multiple_of(16), err, "work lists or y")?;
        let (mut pq, mut pa, mut px, mut pd, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x.q.device_ptr(), x.d.device_ptr(), y.dptr());
        let (mut n, mut k) = (m.n, m.k);
        if let Some(input) = input {
            // Split K when the grid would be too small to fill the GPU (dense layers, short
            // prompts); partial sums are added atomically into a zeroed y.
            let kt = m.k / 64;
            let blocks = (m.n / 64) * n_items;
            let mut splits = if blocks >= 256 || astral_core::settings::var_os("ASTRAL_NO_SPLITK").is_some() { 1 } else { 256u32.div_ceil(blocks).min(kt).min(8) };
            let y_len = y_rows as u64 * m.n as u64;
            if let Some(ws) = self.split_ws.as_ref() {
                splits = splits.min((ws.len() as u64 / y_len).clamp(1, 8) as u32);
            }
            let mut ktps = kt.div_ceil(splits);
            let splits = kt.div_ceil(ktps);
            // With a workspace the splits store partial sums there (deterministic); else they add
            // atomically into a zeroed y.
            let ws = self.split_ws.as_ref().filter(|_| splits > 1);
            let mut partial = ws.is_some() as u32;
            let mut py = ws.map_or(py, |ws| ws.device_ptr());
            if splits > 1 {
                let (mut pz, mut nz) = (py, splits as u64 * y_len);
                if ws.is_none() {
                    nz = y_len;
                }
                let mut zp = [param(&mut pz), param(&mut nz)];
                let zc = LaunchConfig { grid: ((nz as u32).div_ceil(256).min(4096), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
                // SAFETY: y holds at least y_rows * n floats (checked above).
                unsafe { self.zero.launch(zc, stream, &mut zp) }?;
            }
            let mut cfg = LaunchConfig { grid: (m.n / 64, n_items, splits), block: (128, 1, 1), shared_mem_bytes: 0 };
            match input {
                Mma64Input::IqS8(si) => {
                    let w8 = self.iq_s8_policy.t128 && self.iq_s8_policy.raw && self.iq_w8;
                    if w8 {
                        cfg.block = (256, 1, 1);
                    }
                    let mut params = [
                        param(&mut pq),
                        param(&mut px),
                        param(&mut pd),
                        param(&mut py),
                        param(&mut n),
                        param(&mut k),
                        param(&mut w.mq),
                        param(&mut w.pi),
                        param(&mut w.pxi),
                        param(&mut w.pyi),
                        param(&mut w.il),
                        param(&mut w.xr),
                        param(&mut w.yr),
                        param(&mut w.psc),
                        param(&mut w.nm),
                        param(&mut ktps),
                        param(&mut partial),
                    ];
                    let f = match (self.iq_s8_policy.t128, self.iq_s8_policy.raw) {
                        _ if w8 => &self.iq_s8_t128w_fn[si],
                        (true, true) => &self.iq_s8_t128r_fn[si],
                        (true, false) => &self.iq_s8_t128_fn[si],
                        _ => &self.iq_s8_fn[si],
                    };
                    // SAFETY: params match GEMM_IQ_S8_ENTRY; the IQ plane was validated at upload (k / 256 blocks per row), the int8 / scale planes hold max_slots >= x_rows rows of k, the work lists cover n_items /
                    // idx_len, y (or the split workspace) covers y_rows x n per split, the kernel clamps every index (an item's count
                    // to the kernel's token tile, which matches iq_s8_tok); n % 64 and k % 256 checked.
                    unsafe { f.launch(cfg, stream, &mut params) }?;
                }
                Mma64Input::F16(mut ph) => {
                    let mut params = [
                        param(&mut pq),
                        param(&mut pa),
                        param(&mut ph),
                        param(&mut py),
                        param(&mut n),
                        param(&mut k),
                        param(&mut w.mq),
                        param(&mut w.ma),
                        param(&mut w.pi),
                        param(&mut w.pxi),
                        param(&mut w.pyi),
                        param(&mut w.il),
                        param(&mut w.xr),
                        param(&mut w.yr),
                        param(&mut w.psc),
                        param(&mut w.nm),
                        param(&mut ktps),
                        param(&mut partial),
                    ];
                    let f3 = if fi >= 2 { &self.mma_iq[fi - 2] } else { &self.mma3[fi] };
                    // SAFETY: params match GEMM_MMA3_ENTRY (and GEMM_IQ_MMA_ENTRY, the same list) in gemv.cu; planes validated at upload, the
                    // f16 plane holds max_slots >= x_rows rows of k, the work lists cover n_items /
                    // idx_len, y covers y_rows, the kernel clamps every index; n, k % 64 checked above.
                    unsafe { f3.launch(cfg, stream, &mut params) }?;
                }
            }
            if let Some(ws) = ws {
                let (mut pw, mut po, mut nn, mut ns) = (ws.device_ptr(), y.dptr(), y_len, splits);
                let mut sp = [param(&mut pw), param(&mut po), param(&mut nn), param(&mut ns)];
                let sc = LaunchConfig { grid: ((y_len as u32).div_ceil(256).min(4096), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
                // SAFETY: matches astral_sum_splits_f32; the workspace holds splits * y_len floats
                // (splits capped by its length above) and y holds y_len (checked).
                unsafe { self.sum_splits.launch(sc, stream, &mut sp) }?;
            }
            return Ok(());
        }
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut px),
            param(&mut pd),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut w.mq),
            param(&mut w.ma),
            param(&mut w.pi),
            param(&mut w.pxi),
            param(&mut w.pyi),
            param(&mut w.il),
            param(&mut w.xr),
            param(&mut w.yr),
            param(&mut w.psc),
            param(&mut w.nm),
        ];
        // The pipelined kernel needs whole 64-row tiles and 64-wide K stages.
        let v2 = m.n.is_multiple_of(64) && m.k.is_multiple_of(64) && astral_core::settings::var_os("ASTRAL_MMA_V1").is_none();
        let (f, cfg) = if v2 {
            (&self.mma2[fi], LaunchConfig { grid: (m.n / 64, n_items, 1), block: (128, 1, 1), shared_mem_bytes: 0 })
        } else {
            (&self.mma[fi], LaunchConfig { grid: (m.n.div_ceil(128), n_items, 1), block: (256, 1, 1), shared_mem_bytes: 0 })
        };
        // SAFETY: params match GEMM_MMA_ENTRY / GEMM_MMA2_ENTRY in gemv.cu (same signature);
        // planes validated at upload, the work lists cover n_items / idx_len, y covers y_rows,
        // and the kernels clamp every index (v2 also needs n % 64 == 0 and k % 64 == 0).
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// K22-N2: switches whether [`Gemv::launch_mma4`], [`Gemv::launch_mma4_situ`] (NVFP4) and [`Gemv::launch_q8_mma4`]
    /// (Q8_0) accumulate each 64-wide K stage in f16 (added to the f32 accumulator once per stage). Lossy; set from
    /// `ASTRAL_F16ACC` when the `Gemv` is made (`1` both families, `fp4` or `q8` one, K22-N2b), off by default (the
    /// self-test runs both forms on the same inputs).
    pub fn set_f16acc(&mut self, on: bool) {
        self.f16acc = on;
        self.f16acc_q8 = on;
    }

    /// K22-N2c: switches the NVFP4 forms that flush every 32 k (the model turns them on by default).
    pub fn set_f16acc_fp4_32(&mut self, on: bool) {
        self.f16acc_fp4_32 = on;
    }

    /// M4-C: whether [`Gemv::launch_tf32`] runs a Q8_0 matrix on f16 mma (`astral_gemm_q8_0_f16`; activations rounded to
    /// f16 instead of TF32, f32 sums) instead of TF32 mma. Off by default; `ASTRAL_Q4_DENSE_MMA=f16` turns it on.
    pub fn set_q8_f16(&mut self, on: bool) {
        self.q8_f16 = on;
    }

    /// K22-E: whether [`Gemv::launch_q8_mma4`] gives exactly what [`Gemv::launch_mma`] gives for `m`
    /// over `n_items` items of up to 64 tokens: a Q8_0 matrix on the f16 path whose `m.n / 64` x
    /// `n_items` grid is big enough that `launch_mma` does not split K.
    pub fn q8_mma4_exact(&self, m: &GemvMatrix, x: &QAct, n_items: u32) -> bool {
        m.ty == GemvType::Q8_0
            && !m.q6
            && m.plain_rows()
            && x.h.is_some()
            && m.n.is_multiple_of(128)
            && m.k.is_multiple_of(64)
            && m.k == x.k
            && u64::from(m.n / 64) * u64::from(n_items) >= 256
            && astral_core::settings::var_os("ASTRAL_MMA_INT8").is_none()
    }

    /// Shared 128 x 128 tile mma4 launch path for [`Gemv::launch_q8_mma4`] and [`Gemv::launch_mma4`].
    #[allow(clippy::too_many_arguments)]
    fn launch_mma4_with(
        &self,
        what: &str,
        f: &Function,
        mat_ok: bool,
        stream: &Stream,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        y: &mut dyn DevMut<f32>,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
        xidx: &DeviceBuffer<u32>,
        yidx: &DeviceBuffer<u32>,
        idx_len: u32,
    ) -> Result<()> {
        let Some(h) = x.h.as_ref() else { return Err(invalid(format!("{what}: activations have no f16 copy"))) };
        let ok = mat_ok && m.plain_rows() && m.n.is_multiple_of(128) && m.k.is_multiple_of(64);
        let err = || format!("{what}: {:?} n {} k {} (activations k {})", m.ty, m.n, m.k, x.k);
        let mut w = Self::mma_work(what, m, x, x_rows, y_rows, items, n_items, xidx, yidx, idx_len, Some(y.dlen()), ok, err, "work lists or y")?;
        let (mut pq, mut pa, mut ph, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), h.device_ptr(), y.dptr());
        let (mut n, mut k) = (m.n, m.k);
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut ph),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut w.mq),
            param(&mut w.ma),
            param(&mut w.pi),
            param(&mut w.pxi),
            param(&mut w.pyi),
            param(&mut w.il),
            param(&mut w.xr),
            param(&mut w.yr),
            param(&mut w.psc),
            param(&mut w.nm),
        ];
        let cfg = LaunchConfig { grid: (m.n / 128, n_items, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_gemm_q8_0_mma4 / GEMM_MMA4_ENTRY (and their f16acc forms) in gemv.cu;
        // planes validated at upload (Q8_0 scale rows of k / 16 bytes, 4-byte aligned since k % 64 == 0), the
        // f16 plane holds max_slots >= x_rows rows of k, the work lists cover n_items / idx_len, y covers
        // y_rows, the kernel clamps every index; n % 128 and k % 64 checked above.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// K22-E: dense Q8_0 GEMM of prefill on the 128 x 128 tile (`astral_gemm_q8_0_mma4`), items of
    /// up to 128 tokens ([`MmaWork::push_chunked`]). Where [`Gemv::q8_mma4_exact`] holds for the
    /// same rows in 64-token items, the outputs equal [`Gemv::launch_mma`]'s bit for bit. Needs
    /// `m.n % 128 == 0`, `m.k % 64 == 0` and activations with an f16 copy.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q8_mma4(
        &self,
        stream: &Stream,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        y: &mut dyn DevMut<f32>,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
        xidx: &DeviceBuffer<u32>,
        yidx: &DeviceBuffer<u32>,
        idx_len: u32,
    ) -> Result<()> {
        let f = if self.f16acc_q8 { &self.q8_mma4h } else { &self.q8_mma4 };
        self.launch_mma4_with("launch_q8_mma4", f, m.ty == GemvType::Q8_0 && !m.q6, stream, m, x, x_rows, y, y_rows, items, n_items, xidx, yidx, idx_len)
    }

    /// Big-tile tensor-core GEMM for dense NVFP4 layers (prefill): like the f16 path of
    /// [`Gemv::launch_mma`] but with items of up to 128 tokens ([`MmaWork::push_chunked`]).
    /// Needs `m.n % 128 == 0`, `m.k % 64 == 0` and activations with an f16 copy.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mma4(
        &self,
        stream: &Stream,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        y: &mut dyn DevMut<f32>,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
        xidx: &DeviceBuffer<u32>,
        yidx: &DeviceBuffer<u32>,
        idx_len: u32,
    ) -> Result<()> {
        let f = if self.f16acc_fp4_32 {
            &self.mma4h32
        } else if self.f16acc {
            &self.mma4h
        } else {
            &self.mma4
        };
        self.launch_mma4_with("launch_mma4", f, m.ty == GemvType::Nvfp4, stream, m, x, x_rows, y, y_rows, items, n_items, xidx, yidx, idx_len)
    }

    /// K22-C: [`Gemv::launch_mma4`] on an NVFP4 gate_up matrix (`m.n = 2 * out.k`, gate rows first)
    /// with SiTU (`beta`, `lb`) and the int8 / f16 quantisation of the result written straight into
    /// `out` (row `yidx[i]` per pair), as `astral_ink_situ_q8` would from the f32 gate_up output.
    /// Needs `out.k % 64 == 0`, `m.k % 64 == 0` and f16 copies on both sides.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mma4_situ(
        &self,
        stream: &Stream,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        out: &mut QAct,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
        xidx: &DeviceBuffer<u32>,
        yidx: &DeviceBuffer<u32>,
        idx_len: u32,
        beta: f32,
        lb: f32,
    ) -> Result<()> {
        let Some(h) = x.h.as_ref() else { return Err(invalid("launch_mma4_situ: activations have no f16 copy".into())) };
        let n_ff = out.k;
        let ok = m.ty == GemvType::Nvfp4 && m.plain_rows() && m.n == 2 * n_ff && n_ff.is_multiple_of(64) && m.k.is_multiple_of(64) && out.h.is_some();
        let err = || format!("launch_mma4_situ: {:?} n {} k {} (activations k {}, out k {})", m.ty, m.n, m.k, x.k, n_ff);
        let mut w = Self::mma_work("launch_mma4_situ", m, x, x_rows, y_rows, items, n_items, xidx, yidx, idx_len, None, ok, err, "work lists")?;
        let (mut oq, mut od, mut oh) = out.planes_for(y_rows)?;
        let (mut pq, mut pa, mut ph) = (m.qs.device_ptr(), m.aux.device_ptr(), h.device_ptr());
        let (mut n, mut k, mut be, mut l) = (n_ff, m.k, beta, lb);
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut ph),
            param(&mut oq),
            param(&mut od),
            param(&mut oh),
            param(&mut n),
            param(&mut k),
            param(&mut w.mq),
            param(&mut w.ma),
            param(&mut w.pi),
            param(&mut w.pxi),
            param(&mut w.pyi),
            param(&mut w.il),
            param(&mut w.xr),
            param(&mut w.yr),
            param(&mut w.psc),
            param(&mut w.nm),
            param(&mut be),
            param(&mut l),
        ];
        let cfg = LaunchConfig { grid: (n_ff / 64, n_items, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        let f = if self.f16acc_fp4_32 {
            &self.mma4h32_situ
        } else if self.f16acc {
            &self.mma4h_situ
        } else {
            &self.mma4_situ
        };
        // SAFETY: params match astral_gemm_nvfp4_mma4_situ in gemv.cu; planes validated at upload, the f16
        // plane holds max_slots >= x_rows rows of k, out holds y_rows (checked by planes_for) rows of n_ff
        // with an f16 plane, the work lists cover n_items / idx_len, the kernel clamps every index.
        // astral_gemm_nvfp4_mma4h_situ takes the same parameters.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// Tensor-core GEMM on the fragment layout ([`GemvMatrix::add_frag`]) for prefill: items of
    /// up to 128 tokens ([`MmaWork::push_chunked`]); `m.n % 128 == 0`, `m.k % 64 == 0`,
    /// activations with an f16 copy.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mma5(
        &self,
        stream: &Stream,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        y: &mut dyn DevMut<f32>,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
        xidx: &DeviceBuffer<u32>,
        yidx: &DeviceBuffer<u32>,
        idx_len: u32,
    ) -> Result<()> {
        let Some(h) = x.h.as_ref() else { return Err(invalid("launch_mma5: activations have no f16 copy".into())) };
        let Some((fq, fs)) = m.frag.as_ref() else { return Err(invalid("launch_mma5: matrix has no fragment layout".into())) };
        let ok = m.n.is_multiple_of(128) && m.k.is_multiple_of(64);
        let err = || format!("launch_mma5: n {} k {} (activations k {})", m.n, m.k, x.k);
        let mut w = Self::mma_work("launch_mma5", m, x, x_rows, y_rows, items, n_items, xidx, yidx, idx_len, Some(y.dlen()), ok, err, "planes, work lists or y")?;
        let plane = m.n_mats as usize * m.n as usize * m.k as usize;
        if fq.len() < plane / 2 || fs.len() < plane / 16 {
            return Err(invalid("launch_mma5: planes, work lists or y too small".into()));
        }
        let (mut pq, mut pa, mut ph, mut py) = (fq.device_ptr(), fs.device_ptr(), h.device_ptr(), y.dptr());
        let (mut n, mut k) = (m.n, m.k);
        // Split K when the grid is too small to fill the GPU (about 2 blocks per SM resident).
        let kc = m.k / 64;
        let blocks = (m.n / 128) * n_items;
        let splits = if blocks >= 384 || astral_core::settings::var_os("ASTRAL_NO_SPLITK").is_some() { 1 } else { 512u32.div_ceil(blocks).min(kc).min(8) };
        let mut kcps = kc.div_ceil(splits);
        let splits = kc.div_ceil(kcps);
        if splits > 1 {
            let (mut pz, mut nz) = (y.dptr(), (y_rows as u64) * m.n as u64);
            let mut zp = [param(&mut pz), param(&mut nz)];
            let zc = LaunchConfig { grid: ((nz as u32).div_ceil(256).min(4096), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: y holds at least y_rows * n floats (checked above).
            unsafe { self.zero.launch(zc, stream, &mut zp) }?;
        }
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut ph),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut w.pi),
            param(&mut w.pxi),
            param(&mut w.pyi),
            param(&mut w.il),
            param(&mut w.xr),
            param(&mut w.yr),
            param(&mut w.psc),
            param(&mut w.nm),
            param(&mut kcps),
        ];
        // SAFETY: params match astral_gemm_nvfp4_mma5; the fragment planes hold n_mats * n * k
        // values (checked), the f16 activations max_slots >= x_rows rows of k, the work lists
        // cover n_items / idx_len, y covers y_rows; the kernel clamps every index.
        // v6 (32 x 64 warp tiles, `ASTRAL_MMA6=1`) measured slower than v5 on Qwen3.8 prefill.
        // Hopper (sm_90a build on an sm_90 device): the warpgroup-MMA kernel; else v5.
        let hopper = astral_kernels_src_has_sm90a() && stream.context().device().compute_capability().map(|(m, _)| m == 9).unwrap_or(false);
        let (f, smem) = if hopper && astral_core::settings::var_os("ASTRAL_NO_WGMMA").is_none() {
            if astral_core::settings::var_os("ASTRAL_WGMMA1").is_some() {
                (&self.wgmma, 0)
            } else {
                (&self.wgmma2, WGMMA2_SMEM)
            }
        } else {
            (&self.mma5, 0)
        };
        let cfg = LaunchConfig { grid: (m.n / 128, n_items, splits), block: (256, 1, 1), shared_mem_bytes: smem };
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// Weight rows per warp of the int8-activation kernels (`QShape` in gemv.cu).
    fn q_rows_per_warp(ty: GemvType) -> u32 {
        if ty == GemvType::Q8_0 {
            1
        } else {
            4
        }
    }

    /// Up to 8 single-matrix Q8_0 products with the same `k` in one launch. Falls back to one
    /// [`Gemv::launch_q`] per item when they do not all qualify.
    /// Whether [`Gemv::launch_q_multi_t`] takes these products.
    pub fn multi_t_ok(items: &[MultiItem], ntok: u32) -> bool {
        let k = items.first().map_or(0, |it| it.m.k);
        (1..=8).contains(&ntok)
            && (1..=8).contains(&items.len())
            && items.iter().all(|it| it.m.ty == GemvType::Q8_0 && !it.m.q6 && it.m.plain_rows() && it.m.n_mats == 1 && it.m.mat_scale.is_none() && it.m.k == k && it.x.k == k && it.x.slots >= ntok)
    }

    /// [`Gemv::launch_q_multi_t`] on int8 tensor cores (`mma.sync m16n8k32`), for 1..=8 tokens:
    /// 16 weight rows per block of 4 warps (K split 4 ways). Used for verify passes and the
    /// draft unless `ASTRAL_SMALL_DP4A=1`.
    pub fn launch_q_multi_mma(&self, stream: &Stream, items: &mut [MultiItem], ntok: u32) -> Result<()> {
        let k = items.first().map_or(0, |it| it.m.k);
        let ok = (1..=8).contains(&ntok)
            && (1..=8).contains(&items.len())
            && k.is_multiple_of(128)
            && items.iter().all(|it| it.m.ty == GemvType::Q8_0 && !it.m.q6 && it.m.plain_rows() && it.m.n_mats == 1 && it.m.mat_scale.is_none() && it.m.k == k && it.x.k == k && it.x.slots >= ntok);
        if !ok {
            return Err(invalid(format!("launch_q_multi_mma: {} products for {ntok} tokens do not qualify", items.len())));
        }
        let mut d = MultiQ8 { qs: [0; 8], aux: [0; 8], xq: [0; 8], xd: [0; 8], y: [0; 8], n: [0; 8], start: [0; 9], count: items.len() as u32 };
        let mut blocks = 0u32;
        for (i, it) in items.iter().enumerate() {
            if it.y.dlen() < (ntok * it.m.n) as usize {
                return Err(invalid(format!("launch_q_multi_mma: y {} has {} values, need {}", i, it.y.dlen(), ntok * it.m.n)));
            }
            d.qs[i] = it.m.qs.device_ptr();
            d.aux[i] = it.m.aux.device_ptr();
            d.xq[i] = it.x.q.device_ptr();
            d.xd[i] = it.x.d.device_ptr();
            d.y[i] = it.y.dptr();
            d.n[i] = it.m.n;
            d.start[i] = blocks;
            blocks += it.m.n.div_ceil(16);
        }
        d.start[items.len()] = blocks;
        let (mut kk, mut t) = (k, ntok);
        let mut params = [param(&mut d), param(&mut kk), param(&mut t)];
        let cfg = LaunchConfig { grid: (blocks, 1, 1), block: (128, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: MultiQ8 mirrors gemv.cu; planes validated at upload, activations hold >= ntok
        // rows of k and each y ntok * n values (checked); k % 128 == 0 for the 4-way K split.
        unsafe { self.multi_mma.launch(cfg, stream, &mut params) }
    }

    /// Whether the small-batch products run on tensor cores ([`Gemv::launch_q_multi_mma`]):
    /// by default unless `ASTRAL_SMALL_DP4A=1`; a model may choose per GPU
    /// ([`Gemv::set_small_mma`]).
    pub fn small_mma(&self) -> bool {
        self.small_mma
    }

    pub fn set_small_mma(&mut self, on: bool) {
        self.small_mma = on;
    }

    /// Up to 8 single-matrix Q8_0 products with the same `k` for `ntok` (2..=8) tokens in one
    /// launch (1 token: the decode form of the same kernel, see `ASTRAL_DECODE_MT`):
    /// `y_i[t] = W_i x_i[t]` (activation rows 0..ntok of each `x_i`, outputs token-major
    /// `[ntok][n_i]`). Each weight row is read once for all tokens. Check [`Gemv::multi_t_ok`].
    pub fn launch_q_multi_t(&self, stream: &Stream, items: &mut [MultiItem], ntok: u32) -> Result<()> {
        if !Self::multi_t_ok(items, ntok) {
            return Err(invalid(format!("launch_q_multi_t: {} products for {ntok} tokens do not qualify", items.len())));
        }
        let k = items[0].m.k;
        if self.small_mma && k.is_multiple_of(128) {
            return self.launch_q_multi_mma(stream, items, ntok);
        }
        let mut d = MultiQ8 { qs: [0; 8], aux: [0; 8], xq: [0; 8], xd: [0; 8], y: [0; 8], n: [0; 8], start: [0; 9], count: items.len() as u32 };
        let mut blocks = 0u32;
        for (i, it) in items.iter().enumerate() {
            if it.y.dlen() < (ntok * it.m.n) as usize {
                return Err(invalid(format!("launch_q_multi_t: y {} has {} values, need {}", i, it.y.dlen(), ntok * it.m.n)));
            }
            d.qs[i] = it.m.qs.device_ptr();
            d.aux[i] = it.m.aux.device_ptr();
            d.xq[i] = it.x.q.device_ptr();
            d.xd[i] = it.x.d.device_ptr();
            d.y[i] = it.y.dptr();
            d.n[i] = it.m.n;
            d.start[i] = blocks;
            blocks += it.m.n.div_ceil(Self::ROWS_PER_BLOCK);
        }
        d.start[items.len()] = blocks;
        let mut kk = k;
        let mut params = [param(&mut d), param(&mut kk)];
        let cfg = LaunchConfig { grid: (blocks, 1, 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: MultiQ8 mirrors gemv.cu; planes validated at upload (n rows of k), activations
        // hold >= ntok rows of k (checked) and each y holds ntok * n values (checked above).
        unsafe { self.multi_t[ntok as usize - 1].launch(cfg, stream, &mut params) }
    }

    pub fn launch_q_multi(&self, stream: &Stream, items: &mut [MultiItem]) -> Result<()> {
        let k = items.first().map_or(0, |it| it.m.k);
        let fused = (1..=8).contains(&items.len())
            && items.iter().all(|it| it.m.ty == GemvType::Q8_0 && !it.m.q6 && it.m.plain_rows() && it.m.n_mats == 1 && it.m.mat_scale.is_none() && it.m.k == k && it.x.k == k && it.x.slots == 1);
        if !fused {
            for it in items.iter_mut() {
                self.launch_q(stream, it.m, it.x, &mut *it.y, None)?;
            }
            return Ok(());
        }
        let mut d = MultiQ8 { qs: [0; 8], aux: [0; 8], xq: [0; 8], xd: [0; 8], y: [0; 8], n: [0; 8], start: [0; 9], count: items.len() as u32 };
        let mut blocks = 0u32;
        for (i, it) in items.iter().enumerate() {
            if it.y.dlen() < it.m.n as usize {
                return Err(invalid(format!("launch_q_multi: y {} has {} values, need {}", i, it.y.dlen(), it.m.n)));
            }
            d.qs[i] = it.m.qs.device_ptr();
            d.aux[i] = it.m.aux.device_ptr();
            d.xq[i] = it.x.q.device_ptr();
            d.xd[i] = it.x.d.device_ptr();
            d.y[i] = it.y.dptr();
            d.n[i] = it.m.n;
            d.start[i] = blocks;
            blocks += it.m.n.div_ceil(Self::ROWS_PER_BLOCK * Self::q_rows_per_warp(GemvType::Q8_0));
        }
        d.start[items.len()] = blocks;
        let mut kk = k;
        let mut params = [param(&mut d), param(&mut kk)];
        let cfg = LaunchConfig { grid: (blocks, 1, 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: MultiQ8 mirrors gemv.cu; every plane was validated at upload (n rows of k),
        // activations hold k values and each y holds n values (checked above).
        unsafe { self.multi.launch(cfg, stream, &mut params) }
    }

    /// `y[s] = W_e x_s` with int8 activations (Q8_0 and NVFP4 weights only). `e = ids[s]` when
    /// ids are given (one slot per id), else `s` over all `n_mats`. A `QAct` holding one vector
    /// is shared by every slot.
    pub fn launch_q(&self, stream: &Stream, m: &GemvMatrix, x: &QAct, y: &mut (impl DevMut<f32> + ?Sized), ids: Option<&dyn Dev<i32>>) -> Result<()> {
        if !m.plain_rows() {
            return Err(invalid("launch_q: an LM head in parts or tiles (only launch and launch_ids read it)".into()));
        }
        if m.q6 {
            return Err(invalid("launch_q: a six-bit matrix (only launch, launch_ids, launch_tf32 and the int8 GEMM read it)".into()));
        }
        let fi = match m.ty {
            GemvType::Q8_0 => 0,
            GemvType::Nvfp4 => 1,
            t => return Err(invalid(format!("launch_q: {t:?} has no int8-activation kernel"))),
        };
        let slots = ids.map_or(m.n_mats, |i| i.dlen() as u32);
        if m.k != x.k || slots == 0 || (x.slots != 1 && x.slots < slots) {
            return Err(invalid(format!("launch_q: matrix k {} / {} slots vs activations k {} x {}", m.k, slots, x.k, x.slots)));
        }
        if y.dlen() < slots as usize * m.n as usize {
            return Err(invalid(format!("launch_q: y has {} values, need {}", y.dlen(), slots * m.n)));
        }
        let (rq, ra) = m.ty.row_bytes(m.k);
        // Native MXFP4 scales (exact, fewer bytes) when the matrix carries them.
        let mx = m.mx_scale.as_ref().filter(|_| astral_core::settings::var_os("ASTRAL_MX_VIA_NVFP4").is_none());
        let (values, aux_ptr, ra) = match mx {
            Some(e) => (m.mx_values.as_ref().unwrap_or(&m.qs), e.device_ptr(), m.k as usize / 32),
            None => (&m.qs, m.aux.device_ptr(), ra),
        };
        let (mut pq, mut pa, mut px, mut pd, mut py) = (values.device_ptr(), aux_ptr, x.q.device_ptr(), x.d.device_ptr(), y.dptr());
        let (mut n, mut k) = (m.n, m.k);
        let (mut mq, mut ma) = ((rq * m.n as usize) as u64, (ra * m.n as usize) as u64);
        let mut shared = (x.slots == 1) as u32;
        let mut pid = ids.map_or(0, |i| i.dptr());
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut nm = m.n_mats;
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut px),
            param(&mut pd),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut ma),
            param(&mut shared),
            param(&mut pid),
            param(&mut psc),
            param(&mut nm),
        ];
        // NVFP4: the shared-memory kernel (activations staged once per block, weights streamed),
        // one row per warp (ASTRAL_GEMV_R=2|4 to override).
        let (f, rows, smem) = if mx.is_some() {
            // Short, wide matrices: split each row's K over 2 / 4 warps.
            let wr = match astral_core::settings::var("ASTRAL_MX_WR").ok().and_then(|v| v.parse::<u32>().ok()) {
                Some(w @ (1 | 2 | 4)) => w,
                _ if m.n * slots <= 8192 && m.k >= 4096 => 2,
                _ => 1,
            };
            match wr {
                2 => (&self.fq_mx_w[0], Self::ROWS_PER_BLOCK / 2, m.k + m.k / 8),
                4 => (&self.fq_mx_w[1], Self::ROWS_PER_BLOCK / 4, m.k + m.k / 8),
                _ => (&self.fq_mx, Self::ROWS_PER_BLOCK, m.k + m.k / 8),
            }
        } else if m.ty == GemvType::Nvfp4 && astral_core::settings::var_os("ASTRAL_GEMV_V1").is_none() {
            let r = match astral_core::settings::var("ASTRAL_GEMV_R").ok().and_then(|v| v.parse::<u32>().ok()) {
                Some(r @ (1 | 2 | 4)) => r,
                _ => 1, // fastest on H100 for every shape measured (Qwen3.8 and Inkling decode)
            };
            let fi = match r {
                1 => 0,
                2 => 1,
                _ => 2,
            };
            (&self.fq_s[fi], Self::ROWS_PER_BLOCK * r, m.k + m.k / 8)
        } else {
            // Long NVFP4 rows: a whole warp per row (more blocks, fewer dependent rounds).
            let long = m.ty == GemvType::Nvfp4 && (m.k >= 8192 || m.n * slots <= 8192);
            let rows = Self::ROWS_PER_BLOCK * if long { 1 } else { Self::q_rows_per_warp(m.ty) };
            (if long { &self.fq_r1 } else { &self.fq[fi] }, rows, 0)
        };
        if smem > 48 * 1024 {
            return Err(invalid(format!("launch_q: k {} needs {smem} bytes of shared memory", m.k)));
        }
        let cfg = LaunchConfig { grid: (m.n.div_ceil(rows), slots, 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: smem };
        // SAFETY: params match gemv.cu's GEMV_Q_ENTRY / astral_gemv_nvfp4_dp4a_r1; planes validated at upload, activations
        // and y checked above; device ids are clamped to n_mats - 1 in the kernel.
        unsafe { f.launch(cfg, stream, &mut params) }
    }
}
