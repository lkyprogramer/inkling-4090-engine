// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Bandwidth probes, RMSNorm and the first MXFP4 kernels.

use super::*;

/// `astral_read_bw_f32x4(const float4* src, u64 n4, float* sink)`.
pub struct ReadBandwidth {
    pub(super) f: Function,
}

impl ReadBandwidth {
    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        Ok(Self { f: reg.function(BASIC, "astral_read_bw_f32x4")? })
    }

    /// Reads all of `src` (length must be a multiple of 4). `sink` needs >= 1 element.
    pub fn launch(&self, stream: &Stream, src: &DeviceBuffer<f32>, sink: &mut DeviceBuffer<f32>, grid: u32) -> Result<()> {
        if !src.len().is_multiple_of(4) || sink.is_empty() || grid == 0 {
            return Err(invalid(format!("read_bw: src.len {} must be a multiple of 4, sink non-empty", src.len())));
        }
        let (mut s, mut n4, mut k) = (src.device_ptr(), (src.len() / 4) as u64, sink.device_ptr());
        let mut params = [param(&mut s), param(&mut n4), param(&mut k)];
        let cfg = LaunchConfig { grid: (grid, 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match the kernel signature; n4*4 == src.len(); sink has >= 1 element.
        unsafe { self.f.launch(cfg, stream, &mut params) }
    }
}

/// `astral_copy_bw_f32x4(const float4* src, float4* dst, u64 n4)`.
pub struct CopyBandwidth {
    pub(super) f: Function,
}

impl CopyBandwidth {
    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        Ok(Self { f: reg.function(BASIC, "astral_copy_bw_f32x4")? })
    }

    pub fn launch(&self, stream: &Stream, src: &DeviceBuffer<f32>, dst: &mut DeviceBuffer<f32>, grid: u32) -> Result<()> {
        if !src.len().is_multiple_of(4) || dst.len() != src.len() || grid == 0 {
            return Err(invalid("copy_bw: equal lengths, multiple of 4".into()));
        }
        let (mut s, mut d, mut n4) = (src.device_ptr(), dst.device_ptr(), (src.len() / 4) as u64);
        let mut params = [param(&mut s), param(&mut d), param(&mut n4)];
        let cfg = LaunchConfig { grid: (grid, 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match the kernel signature; both buffers hold n4*4 floats.
        unsafe { self.f.launch(cfg, stream, &mut params) }
    }
}

/// `astral_rmsnorm_f32(const float* x, const float* w, float* y, unsigned rows, unsigned cols, float eps)`.
pub struct RmsNormF32 {
    pub(super) f: Function,
}

impl RmsNormF32 {
    pub const BLOCK: u32 = 256;

    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        Ok(Self { f: reg.function(BASIC, "astral_rmsnorm_f32")? })
    }

    /// `y[r, :] = x[r, :] / sqrt(mean(x[r, :]^2) + eps) * weight` (weight optional). `x` and
    /// `y` may be the same buffer only through separate calls; pass distinct ranges.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(&self, stream: &Stream, x: &impl Dev<f32>, weight: Option<&dyn Dev<f32>>, y: &mut impl DevMut<f32>, rows: u32, cols: u32, eps: f32) -> Result<()> {
        let n = rows as usize * cols as usize;
        if cols == 0 || rows == 0 {
            return Err(invalid("rmsnorm: rows and cols must be > 0".into()));
        }
        if x.dlen() < n || y.dlen() < n {
            return Err(invalid(format!("rmsnorm: x.len {} / y.len {} < rows*cols {n}", x.dlen(), y.dlen())));
        }
        if let Some(w) = weight
            && w.dlen() < cols as usize
        {
            return Err(invalid(format!("rmsnorm: weight.len {} < cols {cols}", w.dlen())));
        }
        let (mut px, mut pw, mut py) = (x.dptr(), weight.map_or(0, |w| w.dptr()), y.dptr());
        let (mut r, mut c, mut e) = (rows, cols, eps);
        let mut params = [param(&mut px), param(&mut pw), param(&mut py), param(&mut r), param(&mut c), param(&mut e)];
        // Few rows: a wider block cuts the dependent-load rounds per thread.
        let block = if rows < 16 { (cols / 4).next_multiple_of(32).clamp(Self::BLOCK, 1024) } else { Self::BLOCK };
        let cfg = LaunchConfig { grid: (rows, 1, 1), block: (block, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match the kernel signature; sizes checked above; a null weight is handled by the kernel.
        unsafe { self.f.launch(cfg, stream, &mut params) }
    }
}

/// `astral_gemv_mxfp4_f32_b{1..4}(const u8* qs, const u8* es, const float* x, float* y, unsigned N, unsigned K)`.
/// Weight-only MXFP4 GEMV for decode, batch 1..=4 (ADR-0007). One kernel per batch size.
pub struct GemvMxfp4F32 {
    pub(super) f: [Function; 4],
}

impl GemvMxfp4F32 {
    pub const MAX_BATCH: u32 = 4;
    pub const ROWS_PER_BLOCK: u32 = 8;
    /// Largest E8M0 exponent the kernel decodes exactly (see `block_scale` in mxfp4.cu).
    pub const MAX_SCALE_EXP: u8 = 240;

    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        let f = |b: u32| reg.function("mxfp4", &format!("astral_gemv_mxfp4_f32_b{b}"));
        Ok(Self { f: [f(1)?, f(2)?, f(3)?, f(4)?] })
    }

    /// `qs`/`es` are the repacked planes (`astral_quant::repack_mxfp4`) of an `n x k` matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(&self, stream: &Stream, qs: &DeviceBuffer<u8>, es: &DeviceBuffer<u8>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, n: u32, k: u32, b: u32) -> Result<()> {
        let (nn, kk, bb) = (n as usize, k as usize, b as usize);
        if n == 0 || k == 0 || !k.is_multiple_of(32) || b == 0 || b > Self::MAX_BATCH {
            return Err(invalid(format!("gemv_mxfp4: need n > 0, k % 32 == 0, 1 <= b <= 4 (got n {n}, k {k}, b {b})")));
        }
        if qs.len() != nn * kk / 2 || es.len() != nn * kk / 32 || x.len() < bb * kk || y.len() < bb * nn {
            return Err(invalid(format!("gemv_mxfp4: buffer sizes qs {} es {} x {} y {} do not match n {n} k {k} b {b}", qs.len(), es.len(), x.len(), y.len())));
        }
        let (mut pq, mut pe, mut px, mut py) = (qs.device_ptr(), es.device_ptr(), x.device_ptr(), y.device_ptr());
        let (mut a, mut c) = (n, k);
        let mut params = [param(&mut pq), param(&mut pe), param(&mut px), param(&mut py), param(&mut a), param(&mut c)];
        let cfg = LaunchConfig { grid: (n.div_ceil(Self::ROWS_PER_BLOCK), 1, 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match the kernel signature; sizes checked above; K % 32 == 0 keeps
        // every 16-byte qs and x load in bounds and aligned (allocations are 256-byte aligned).
        unsafe { self.f[(b - 1) as usize].launch(cfg, stream, &mut params) }
    }
}

/// `astral_gemm_mxfp4_mma_f32_w{W}u{U}t{T}(const u8* q, const u8* sc, const float* x, float* y, unsigned N, unsigned K, unsigned B)`.
/// MXFP4 weights x f16-rounded activations on tensor cores, batch 1..=8 (ADR-0007, v2.3).
pub struct GemmMxfp4MmaF32 {
    /// (variant, f32-activation entry, f16-activation entry)
    variants: Vec<(MmaVariant, Function, Function)>,
    /// Variant index used for f32 and for f16 activations.
    chosen_f32: usize,
    chosen_f16: usize,
    sm_count: std::sync::OnceLock<u32>,
}

/// One compiled instantiation of the tensor-core kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmaVariant {
    pub warps: u32,
    pub unroll: u32,
    pub tile_k: u32,
}

impl MmaVariant {
    pub const ALL: [MmaVariant; 6] = [
        MmaVariant { warps: 4, unroll: 8, tile_k: 1024 },
        MmaVariant { warps: 4, unroll: 16, tile_k: 1024 },
        MmaVariant { warps: 8, unroll: 4, tile_k: 1024 },
        MmaVariant { warps: 8, unroll: 8, tile_k: 1024 },
        MmaVariant { warps: 2, unroll: 8, tile_k: 1024 },
        MmaVariant { warps: 2, unroll: 16, tile_k: 512 },
    ];

    pub fn name(&self) -> String {
        format!("w{}u{}t{}", self.warps, self.unroll, self.tile_k)
    }

    pub fn rows_per_block(&self) -> u32 {
        16 * self.warps
    }
}

impl GemmMxfp4MmaF32 {
    pub const MAX_BATCH: u32 = 8;
    /// Default variants from sweeps on the H100 PCIe (2026-11-24), both at 8 blocks/SM.
    /// f32 activations (synchronous staging): w4u8t1024. f16 activations (cp.async double
    /// buffering): w8u8t1024, which keeps batch 8 within 6-8% of batch 1 per byte.
    pub const DEFAULT_F32: MmaVariant = MmaVariant { warps: 4, unroll: 8, tile_k: 1024 };
    pub const DEFAULT_F16: MmaVariant = MmaVariant { warps: 8, unroll: 8, tile_k: 1024 };

    /// Loads every variant; `ASTRAL_MMA_VARIANT=w4u8t1024` (for example) selects one.
    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        let mut variants = Vec::new();
        for v in MmaVariant::ALL {
            variants.push((v, reg.function("mxfp4_mma", &format!("astral_gemm_mxfp4_mma_f32_{}", v.name()))?, reg.function("mxfp4_mma", &format!("astral_gemm_mxfp4_mma_f16x_{}", v.name()))?));
        }
        let want = astral_core::settings::var("ASTRAL_MMA_VARIANT").ok();
        let pick = |default: MmaVariant| {
            variants
                .iter()
                .position(|(v, _, _)| match &want {
                    Some(w) => v.name() == *w,
                    None => *v == default,
                })
                .ok_or_else(|| invalid(format!("unknown ASTRAL_MMA_VARIANT {want:?}")))
        };
        let (chosen_f32, chosen_f16) = (pick(Self::DEFAULT_F32)?, pick(Self::DEFAULT_F16)?);
        Ok(Self { variants, chosen_f32, chosen_f16, sm_count: std::sync::OnceLock::new() })
    }

    /// The variant used for f32 (`false`) or f16 (`true`) activations.
    pub fn variant(&self, f16_activations: bool) -> MmaVariant {
        self.variants[if f16_activations { self.chosen_f16 } else { self.chosen_f32 }].0
    }

    /// Blocks per SM to aim for when choosing the K split. At 2 the kernel was latency-bound
    /// (14% achieved occupancy, ncu 2026-11-24); for the default variant a sweep of 4..16 on
    /// the H100 PCIe was best at 8 (performance is a sawtooth in this value because the split
    /// count quantises into waves). Overridable with `ASTRAL_MMA_BLOCKS_PER_SM`.
    fn blocks_per_sm() -> u32 {
        astral_core::settings::var("ASTRAL_MMA_BLOCKS_PER_SM").ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0).unwrap_or(8)
    }

    /// Splits K so every SM holds about `blocks_per_sm` blocks. Each split stages only its own
    /// slice of the activations, so splitting adds no activation traffic.
    fn k_splits(&self, stream: &Stream, v: MmaVariant, n: u32, k: u32) -> Result<u32> {
        let sms = match self.sm_count.get() {
            Some(&v) => v,
            None => {
                let v = stream.context().device().attribute(astral_gpu::attr::MULTIPROCESSOR_COUNT)?.max(1) as u32;
                *self.sm_count.get_or_init(|| v)
            }
        };
        let blocks = n.div_ceil(v.rows_per_block());
        Ok((Self::blocks_per_sm() * sms).div_ceil(blocks).clamp(1, (k / 64).min(32)))
    }

    /// `q`/`sc` come from `astral_quant::repack_mxfp4_mma` for an `n x k` matrix.
    /// When the K dimension is split, `y` is zeroed and accumulated with atomics on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(&self, stream: &Stream, q: &DeviceBuffer<u8>, sc: &DeviceBuffer<u8>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, n: u32, k: u32, b: u32) -> Result<()> {
        self.launch_impl(stream, q, sc, x.device_ptr(), x.len(), false, y, n, k, b)
    }

    /// Same, with activations already in f16 (`x` holds f16 bit patterns).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_f16(&self, stream: &Stream, q: &DeviceBuffer<u8>, sc: &DeviceBuffer<u8>, x: &DeviceBuffer<u16>, y: &mut DeviceBuffer<f32>, n: u32, k: u32, b: u32) -> Result<()> {
        self.launch_impl(stream, q, sc, x.device_ptr(), x.len(), true, y, n, k, b)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_impl(
        &self,
        stream: &Stream,
        q: &DeviceBuffer<u8>,
        sc: &DeviceBuffer<u8>,
        x_ptr: astral_gpu::DevicePtr,
        x_len: usize,
        x_f16: bool,
        y: &mut DeviceBuffer<f32>,
        n: u32,
        k: u32,
        b: u32,
    ) -> Result<()> {
        let (nn, kk, bb) = (n as usize, k as usize, b as usize);
        if n == 0 || !n.is_multiple_of(16) || k == 0 || !k.is_multiple_of(64) || b == 0 || b > Self::MAX_BATCH {
            return Err(invalid(format!("gemm_mxfp4_mma: need n % 16 == 0, k % 64 == 0, 1 <= b <= 8 (got n {n}, k {k}, b {b})")));
        }
        if q.len() != nn * kk / 2 || sc.len() != nn * kk / 32 || x_len < bb * kk || y.len() < bb * nn {
            return Err(invalid(format!("gemm_mxfp4_mma: buffer sizes q {} sc {} x {x_len} y {} do not match n {n} k {k} b {b}", q.len(), sc.len(), y.len())));
        }
        let (v, f32_entry, f16_entry) = &self.variants[if x_f16 { self.chosen_f16 } else { self.chosen_f32 }];
        let f = if x_f16 { f16_entry } else { f32_entry };
        let splits = self.k_splits(stream, *v, n, k)?;
        if splits > 1 {
            y.zero_async(stream)?;
        }
        let (mut pq, mut ps, mut px, mut py) = (q.device_ptr(), sc.device_ptr(), x_ptr, y.device_ptr());
        let (mut a, mut c, mut d) = (n, k, b);
        let mut params = [param(&mut pq), param(&mut ps), param(&mut px), param(&mut py), param(&mut a), param(&mut c), param(&mut d)];
        let cfg = LaunchConfig { grid: (n.div_ceil(v.rows_per_block()), splits, 1), block: (32 * v.warps, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match the kernel signature (f32 or f16 activations, chosen together with
        // the entry point); sizes and divisibility checked above, which keeps every weight and
        // activation load in bounds and aligned (allocations are 256-byte aligned).
        unsafe { f.launch(cfg, stream, &mut params) }
    }
}
