// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Work items of the grouped GEMMs and quantised activations.

use super::*;

/// Tokens per work item of [`Gemv::launch_mma`] (`MMA_TOK` in gemv.cu).
pub const MMA_TOKENS: usize = 64;

/// Work lists for [`Gemv::launch_mma`]: items `[e, start, count]` over index arrays mapping
/// each item's tokens to activation rows (`xidx`) and output rows (`yidx`).
#[derive(Debug, Default, Clone)]
pub struct MmaWork {
    pub items: Vec<u32>,
    pub xidx: Vec<u32>,
    pub yidx: Vec<u32>,
}

impl MmaWork {
    /// Adds the (activation row, output row) pairs of matrix `e`, in items of up to 64.
    pub fn push(&mut self, e: u32, rows: &[(u32, u32)]) {
        self.push_chunked(e, rows, MMA_TOKENS);
    }

    /// As [`MmaWork::push`] with items of up to `chunk` tokens (128 for [`Gemv::launch_mma4`]).
    pub fn push_chunked(&mut self, e: u32, rows: &[(u32, u32)], chunk: usize) {
        for chunk in rows.chunks(chunk) {
            self.items.extend_from_slice(&[e, self.xidx.len() as u32, chunk.len() as u32]);
            for &(x, y) in chunk {
                self.xidx.push(x);
                self.yidx.push(y);
            }
        }
    }

    pub fn n_items(&self) -> u32 {
        (self.items.len() / 3) as u32
    }
}

/// Dynamic shared memory of `astral_gemm_nvfp4_wgmma2`: 3 stages of `G7Stage` (21504 bytes).
pub(super) const WGMMA2_SMEM: u32 = 3 * 21504;

/// Whether the kernels were built for sm_90a (wgmma).
pub(super) fn astral_kernels_src_has_sm90a() -> bool {
    crate::BUILT_ARCHS.iter().any(|a| a.contains("90a"))
}

/// Activation rows per [`QItem`] (`NB` in gemv.cu).
pub const QITEM_ROWS: usize = 8;

/// K25: warps per block of `astral_gemm_nvfp4_items1` (its `__launch_bounds__`).
pub(super) const ITEMS1_WARPS: u32 = 6;

/// One work item of [`Gemv::launch_items`]: matrix `e` times activation rows `xi[..n]`,
/// written to output rows `yi[..n]` (`struct QItem` of gemv.cu).
#[derive(Debug, Clone, Copy, Default)]
pub struct QItem {
    pub e: u32,
    pub n: u32,
    pub xi: [u32; QITEM_ROWS],
    pub yi: [u32; QITEM_ROWS],
}

impl QItem {
    pub const WORDS: usize = 2 + 2 * QITEM_ROWS;

    /// Items as the u32 words the kernel reads.
    pub fn words(items: &[QItem]) -> Vec<u32> {
        let mut w = Vec::with_capacity(items.len() * Self::WORDS);
        for it in items {
            w.push(it.e);
            w.push(it.n);
            w.extend_from_slice(&it.xi);
            w.extend_from_slice(&it.yi);
        }
        w
    }

    /// Dense items over rows `0..rows` (output row = activation row), matrix 0.
    pub fn dense(rows: u32) -> Vec<QItem> {
        (0..rows.div_ceil(QITEM_ROWS as u32))
            .map(|c| {
                let mut it = QItem { e: 0, ..Default::default() };
                for b in 0..QITEM_ROWS as u32 {
                    let r = c * QITEM_ROWS as u32 + b;
                    if r < rows {
                        it.xi[it.n as usize] = r;
                        it.yi[it.n as usize] = r;
                        it.n += 1;
                    }
                }
                it
            })
            .collect()
    }
}

/// Validated work-list pointers, matrix byte strides, and shared scalars for grouped MMA launchers.
pub(super) struct MmaWorkPtrs {
    pub(super) mq: u64,
    pub(super) ma: u64,
    pub(super) pi: DevicePtr,
    pub(super) pxi: DevicePtr,
    pub(super) pyi: DevicePtr,
    pub(super) il: u32,
    pub(super) xr: u32,
    pub(super) yr: u32,
    pub(super) psc: DevicePtr,
    pub(super) nm: u32,
}

/// `struct MultiQ8` of gemv.cu, passed by value.
#[repr(C)]
pub(super) struct MultiQ8 {
    pub(super) qs: [DevicePtr; 8],
    pub(super) aux: [DevicePtr; 8],
    pub(super) xq: [DevicePtr; 8],
    pub(super) xd: [DevicePtr; 8],
    pub(super) y: [DevicePtr; 8],
    pub(super) n: [u32; 8],
    pub(super) start: [u32; 9],
    pub(super) count: u32,
}

/// One product of [`Gemv::launch_q_multi`]: `y = m x`.
pub struct MultiItem<'a> {
    pub m: &'a GemvMatrix,
    pub x: &'a QAct,
    pub y: &'a mut dyn DevMut<f32>,
}

/// Activations quantised to int8 per 32 values (`d = amax / 127`, llama.cpp's q8_1 scheme)
/// for [`Gemv::launch_q`]. Holds up to `max_slots` vectors of `k` values.
pub struct QAct {
    pub(super) q: DeviceBuffer<i8>,
    pub(super) d: DeviceBuffer<f32>,
    /// The same activations in f16 (prefill tensor-core GEMM); written only when allocated.
    pub(super) h: Option<DeviceBuffer<u16>>,
    /// Per-16-element scaled activation sums (`d * sum16`, `k / 16` floats per slot, for Q4_K); written only when allocated.
    pub(super) s: Option<DeviceBuffer<f32>>,
    pub k: u32,
    pub max_slots: u32,
    /// Vectors held by the last [`Gemv::quantize`] (1 = shared by every slot).
    pub slots: u32,
}

/// Values of a [`QAct`] plane. The kernels index them with 32 bits.
fn plane_len(k: u32, max_slots: u32) -> Result<usize> {
    k.checked_mul(max_slots).map(|n| n as usize).ok_or_else(|| invalid(format!("qact: {max_slots} vectors of {k} values are too many")))
}

impl QAct {
    /// Validate the same 32-bit shape for header inspection and device allocation.
    pub fn elements(k: u32, max_slots: u32) -> Result<usize> {
        if k == 0 || !k.is_multiple_of(32) || max_slots == 0 {
            return Err(invalid(format!("qact: k {k} must be a positive multiple of 32")));
        }
        plane_len(k, max_slots)
    }

    /// Whether these activations carry the f16 copy that the prefill f16 GEMMs read.
    pub fn has_f16(&self) -> bool {
        self.h.is_some()
    }

    /// A new consumer of the same scratch pair requires f16. Only between launches,
    /// after dropping captured graphs. Both copies start empty and must be written
    /// by the next producer. Leave the layout intact on allocation failure.
    pub fn ensure_f16_pair(ctx: &std::sync::Arc<astral_gpu::Context>, a: &mut Self, b: &mut Self) -> Result<u64> {
        let missing = |x: &Self| -> Result<Option<DeviceBuffer<u16>>> {
            if x.has_f16() {
                return Ok(None);
            }
            Ok(Some(DeviceBuffer::zeroed(ctx, plane_len(x.k, x.max_slots)?)?))
        };
        let planes = [missing(a)?, missing(b)?];
        let mut bytes = 0;
        for (x, h) in [a, b].into_iter().zip(planes) {
            if let Some(h) = h {
                bytes += h.bytes() as u64;
                x.h = Some(h);
            }
        }
        Ok(bytes)
    }

    /// Device planes for a kernel that writes `slots` quantised vectors of `k` values.
    /// Planes (int8, scales, optional f16) for a kernel that writes `slots` vectors of `k`.
    pub(crate) fn planes_for(&mut self, slots: u32) -> Result<(DevicePtr, DevicePtr, DevicePtr)> {
        if slots == 0 || slots > self.max_slots {
            return Err(invalid(format!("qact: {slots} vectors, buffer holds {}", self.max_slots)));
        }
        self.slots = slots;
        Ok((self.q.device_ptr(), self.d.device_ptr(), self.h.as_ref().map_or(0, |h| h.device_ptr())))
    }

    /// Device pointers of the int8 values and the per-32 scales.
    pub fn planes(&self) -> (DevicePtr, DevicePtr) {
        (self.q.device_ptr(), self.d.device_ptr())
    }

    /// Device pointer of the per-16-element scaled activation sums (`0` when not allocated).
    pub fn sum_plane(&self) -> DevicePtr {
        self.s.as_ref().map_or(0, |s| s.device_ptr())
    }

    /// Host copy of the f16 plane, when kept (tests).
    pub fn f16_to_host(&self) -> Result<Option<Vec<u16>>> {
        self.h.as_ref().map(|h| h.to_vec()).transpose()
    }

    /// Host copy of the per-16-element scaled activation sums, when kept (tests).
    pub fn sums_to_host(&self) -> Result<Option<Vec<f32>>> {
        self.s.as_ref().map(|s| s.to_vec()).transpose()
    }

    /// Host copies of the int8 values and the per-32 scales (tests and kernel benchmarks).
    pub fn to_host(&self) -> Result<(Vec<i8>, Vec<f32>)> {
        Ok((self.q.to_vec()?, self.d.to_vec()?))
    }

    /// Like [`QAct::new`], also keeping an f16 copy (for [`Gemv::launch_mma`]'s f16 kernels).
    pub fn with_f16(ctx: &std::sync::Arc<astral_gpu::Context>, k: u32, max_slots: u32) -> Result<Self> {
        let mut a = Self::new(ctx, k, max_slots)?;
        a.h = Some(DeviceBuffer::zeroed(ctx, plane_len(k, max_slots)?)?);
        Ok(a)
    }

    /// Like [`QAct::new`], also keeping per-16-element scaled activation sums (`k / 16` floats per slot, for Q4_K).
    pub fn with_sums(ctx: &std::sync::Arc<astral_gpu::Context>, k: u32, max_slots: u32) -> Result<Self> {
        let mut a = Self::new(ctx, k, max_slots)?;
        a.s = Some(DeviceBuffer::zeroed(ctx, plane_len(k, max_slots)? / 16)?);
        Ok(a)
    }

    pub fn new(ctx: &std::sync::Arc<astral_gpu::Context>, k: u32, max_slots: u32) -> Result<Self> {
        let n = Self::elements(k, max_slots)?;
        Ok(Self { q: DeviceBuffer::zeroed(ctx, n)?, d: DeviceBuffer::zeroed(ctx, n / 32)?, h: None, s: None, k, max_slots, slots: 0 })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sizes_from_a_model_file_do_not_wrap() {
        // An expert width of 65600 with 65536 slots is 4,194,304 in u32.
        assert!(super::plane_len(65600, 65536).is_err());
        assert_eq!(super::plane_len(64, 65536).unwrap(), 1 << 22);
        // 256 heads and 65029 splits wrap in u32.
        assert_eq!(crate::qwen4::sparse_workspace(1, 256, 65029), 256 * 65029 * (crate::qwen4::Q4_HD as usize + 2));
        assert_eq!(crate::product(&[1 << 24, 256]), 1 << 32);
        assert_eq!(crate::product(&[u32::MAX; 3]), usize::MAX);
    }
}
