// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The hyper-connection mixes on tensor cores.

use super::*;

impl Gemv {
    /// Q4-21 (P1): the gated-residual mix of `rows` tokens in one launch: `out[t][h] = sum over k of sigm((up a[t])[k H + h])
    /// n[t][k][h] / 4` (`up`: `4 h` BF16 rows of `k`; `a`: `[rows][k]`; `n`: `[rows][4][h]`), f16 mma with f32 sums.
    pub fn set_hc_mix2(&mut self, on: bool) {
        self.hc_mix2 = on;
    }

    /// Q4-21 (`ASTRAL_Q4_HC_MIX64`): the MIX_Q mix in 64-row blocks (the same bits).
    pub fn set_hc_mix64(&mut self, on: bool) {
        self.hc_mix64 = on;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_mma(&self, stream: &Stream, up: &impl Dev<u16>, a: &impl Dev<f32>, n: &impl Dev<f32>, out: &mut impl DevMut<f32>, h: u32, k: u32, rows: u32) -> Result<()> {
        self.hc_mix_mma_any(stream, up, a, n, None, out, h, k, rows)
    }

    /// Q4-21 (`ASTRAL_Q4_HC_LAZY`): [`Gemv::hc_mix_mma`] with `x` the un-normalised streams (`[rows][4][2048]`) and `n` taken as
    /// `x[t][k][i] inv[t][k] w[(k 2048 + i) % w.len()]`, the product `hc_inject_rms` would have stored: the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_mma_norm<T: DeviceCopy>(
        &self,
        stream: &Stream,
        up: &impl Dev<u16>,
        a: &impl Dev<f32>,
        x: &impl Dev<T>,
        inv: &impl Dev<f32>,
        w: &impl Dev<f32>,
        out: &mut impl DevMut<f32>,
        k: u32,
        rows: u32,
    ) -> Result<()> {
        let wl = w.dlen();
        if wl == 0 || wl % 4 != 0 || (4 * 2048) % wl != 0 || w.dptr() % 16 != 0 || inv.dlen() < rows as usize * 4 {
            return Err(invalid(format!("hc_mix_mma_norm: weight {wl}, inv {} for {rows} rows", inv.dlen())));
        }
        self.hc_mix_mma_any(stream, up, a, x, Some((inv.dptr(), w.dptr(), wl as u32)), out, 2048, k, rows)
    }

    /// Q4-21 (`ASTRAL_Q4_MIX_Q`): [`Gemv::hc_mix_mma`] that also quantises `out` per 32 into `q` (`rows` vectors of `h`, with the f16
    /// copy when `q` keeps one) as [`Gemv::quantize`] would: the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_mma_into(&self, stream: &Stream, up: &impl Dev<u16>, a: &impl Dev<f32>, n: &impl Dev<f32>, out: &mut impl DevMut<f32>, h: u32, k: u32, rows: u32, q: &mut QAct) -> Result<()> {
        if q.k != h {
            return Err(invalid(format!("hc_mix_mma_into: activations of {} values, h {h}", q.k)));
        }
        let planes = q.planes_for(rows)?;
        self.hc_mix_mma_q(stream, up, a, n, None, out, h, k, rows, planes)
    }

    /// Q4-21 (`ASTRAL_Q4_MIX_Q`): [`Gemv::hc_mix_mma_norm`] that also quantises `out` into `q` (see [`Gemv::hc_mix_mma_into`]).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_mma_norm_into<T: DeviceCopy>(
        &self,
        stream: &Stream,
        up: &impl Dev<u16>,
        a: &impl Dev<f32>,
        x: &impl Dev<T>,
        inv: &impl Dev<f32>,
        w: &impl Dev<f32>,
        out: &mut impl DevMut<f32>,
        k: u32,
        rows: u32,
        q: &mut QAct,
    ) -> Result<()> {
        let wl = w.dlen();
        if wl == 0 || wl % 4 != 0 || (4 * 2048) % wl != 0 || w.dptr() % 16 != 0 || inv.dlen() < rows as usize * 4 || q.k != 2048 {
            return Err(invalid(format!("hc_mix_mma_norm_into: weight {wl}, inv {} for {rows} rows, activations of {}", inv.dlen(), q.k)));
        }
        let planes = q.planes_for(rows)?;
        self.hc_mix_mma_q(stream, up, a, x, Some((inv.dptr(), w.dptr(), wl as u32)), out, 2048, k, rows, planes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_mix_mma_q<T: DeviceCopy>(
        &self,
        stream: &Stream,
        up: &impl Dev<u16>,
        a: &impl Dev<f32>,
        n: &impl Dev<T>,
        norm: Option<(u64, u64, u32)>,
        out: &mut impl DevMut<f32>,
        h: u32,
        k: u32,
        rows: u32,
        planes: (DevicePtr, DevicePtr, DevicePtr),
    ) -> Result<()> {
        if rows == 0 || !h.is_multiple_of(32) || !k.is_multiple_of(32) || a.dptr() % 16 != 0 || up.dptr() % 16 != 0 || n.dptr() % 8 != 0 || out.dptr() % 8 != 0 {
            return Err(invalid(format!("hc_mix_mma_q: h {h} k {k} rows {rows}")));
        }
        let (r, hh, kk) = (rows as usize, h as usize, k as usize);
        if up.dlen() < 4 * hh * kk || a.dlen() < r * kk || n.dlen() < r * 4 * hh || out.dlen() < r * hh {
            return Err(invalid(format!("hc_mix_mma_q: buffers up {} a {} n {} out {} for h {h} k {k} rows {rows}", up.dlen(), a.dlen(), n.dlen(), out.dlen())));
        }
        let (mut pu, mut pa, mut pn, mut po, mut h_, mut k_, mut t) = (up.dptr(), a.dptr(), n.dptr(), out.dptr(), h, k, rows);
        let (mut pi, mut pw, mut wp) = norm.unwrap_or((0, 0, 0));
        let (mut pq, mut pd, mut ph) = planes;
        let mut params = [
            param(&mut pu),
            param(&mut pa),
            param(&mut pn),
            param(&mut po),
            param(&mut h_),
            param(&mut k_),
            param(&mut t),
            param(&mut pi),
            param(&mut pw),
            param(&mut wp),
            param(&mut pq),
            param(&mut pd),
            param(&mut ph),
        ];
        let bm = if self.hc_mix64 { 64 } else { 128 };
        let cfg = LaunchConfig { grid: (h / 32, rows.div_ceil(bm), 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        let fi = 2 * usize::from(norm.is_some()) + usize::from(self.hc_mix2);
        // L4: f16 streams only on the lazy (normalised as read) forms.
        if f16_streams::<T>("hc_mix_mma_q")? {
            if norm.is_none() {
                return Err(invalid("hc_mix_mma_q: f16 streams without their 1 / rms".into()));
            }
            let f = if self.hc_mix64 { &self.hc_mix_mma64nqh } else { &self.hc_mix_mma_nqh[usize::from(self.hc_mix2)] };
            // SAFETY: as below; _mma_nqh / _mma2nqh / _mma64nqh take the same params with x 16-bit (the same element counts, 4-byte
            // reads at even offsets).
            return unsafe { f.launch(cfg, stream, &mut params) };
        }
        if self.hc_mix64 {
            // SAFETY: as below; _mma64q / _mma64nq take the same params, 64 rows per block.
            return unsafe { self.hc_mix_mma64q[usize::from(norm.is_some())].launch(cfg, stream, &mut params) };
        }
        // SAFETY: params match HC_MIX_Q_ENTRY; the buffers were size-checked as for hc_mix_mma (and the norm's inputs as for
        // hc_mix_mma_norm), the planes come from QAct::planes_for (rows <= max_slots vectors of h values, the f16 plane null when
        // absent), and rows past `rows` are neither read nor written.
        unsafe { self.hc_mix_mma_q[fi].launch(cfg, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mix_mma_any<T: DeviceCopy>(
        &self,
        stream: &Stream,
        up: &impl Dev<u16>,
        a: &impl Dev<f32>,
        n: &impl Dev<T>,
        norm: Option<(u64, u64, u32)>,
        out: &mut impl DevMut<f32>,
        h: u32,
        k: u32,
        rows: u32,
    ) -> Result<()> {
        if rows == 0 || !h.is_multiple_of(32) || !k.is_multiple_of(32) || a.dptr() % 16 != 0 || up.dptr() % 16 != 0 || n.dptr() % 8 != 0 || out.dptr() % 8 != 0 {
            return Err(invalid(format!("hc_mix_mma: h {h} k {k} rows {rows}")));
        }
        let (r, hh, kk) = (rows as usize, h as usize, k as usize);
        if up.dlen() < 4 * hh * kk || a.dlen() < r * kk || n.dlen() < r * 4 * hh || out.dlen() < r * hh {
            return Err(invalid(format!("hc_mix_mma: buffers up {} a {} n {} out {} for h {h} k {k} rows {rows}", up.dlen(), a.dlen(), n.dlen(), out.dlen())));
        }
        let (mut pu, mut pa, mut pn, mut po, mut h_, mut k_, mut t) = (up.dptr(), a.dptr(), n.dptr(), out.dptr(), h, k, rows);
        let cfg = LaunchConfig { grid: (h / 32, rows.div_ceil(128), 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        let mix2 = usize::from(self.hc_mix2);
        let xb = f16_streams::<T>("hc_mix_mma")?;
        if xb && norm.is_none() {
            return Err(invalid("hc_mix_mma: f16 streams without their 1 / rms".into()));
        }
        if let Some((mut pi, mut pw, mut wp)) = norm {
            let mut params = [param(&mut pu), param(&mut pa), param(&mut pn), param(&mut po), param(&mut h_), param(&mut k_), param(&mut t), param(&mut pi), param(&mut pw), param(&mut wp)];
            let f = if xb { &self.hc_mix_mma_nh[mix2] } else { &self.hc_mix_mma_n[mix2] };
            // SAFETY: params match astral_q4_hc_mix_mma_n / _mma2n (and _nh / _2nh, x f16: the same element counts, 4-byte reads at even
            // offsets); the buffers were size-checked as for hc_mix_mma, inv holds 4 values per row and the weight's length divides
            // 4 x 2048 and is a multiple of 4 (every 8-byte read of it in bounds and aligned).
            return unsafe { f.launch(cfg, stream, &mut params) };
        }
        let mut params = [param(&mut pu), param(&mut pa), param(&mut pn), param(&mut po), param(&mut h_), param(&mut k_), param(&mut t)];
        let f = if self.hc_mix2 { &self.hc_mix_mma2 } else { &self.hc_mix_mma };
        // SAFETY: params match astral_q4_hc_mix_mma (and _mma2, the same kernel); every buffer was size-checked above for 4 streams,
        // h % 32 == 0 and k % 32 == 0 keep the 16-byte loads of up and a inside their rows, and rows past `rows` are neither read nor
        // written.
        unsafe { f.launch(cfg, stream, &mut params) }
    }
}
