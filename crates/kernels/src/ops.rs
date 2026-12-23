// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Typed launchers. Each validates sizes before launching, so a safe caller cannot
//! make a kernel read or write out of bounds.

use crate::KernelRegistry;
use astral_core::{AstralError, Result};
use astral_gpu::{param, Dev, DevMut, DeviceBuffer, DeviceCopy, DevicePtr, Function, LaunchConfig, Stream};

const BASIC: &str = "p0_basic";

/// L4 (`ASTRAL_Q4_PF_BF16S`): whether residual-stream values of type `T` are BF16 (2 bytes) rather than f32 (4 bytes).
fn bf16_streams<T>(what: &str) -> Result<bool> {
    match std::mem::size_of::<T>() {
        4 => Ok(false),
        2 => Ok(true),
        n => Err(invalid(format!("{what}: {n}-byte stream values"))),
    }
}

fn invalid(msg: String) -> AstralError {
    AstralError::Invalid(msg)
}

/// `astral_read_bw_f32x4(const float4* src, u64 n4, float* sink)`.
pub struct ReadBandwidth {
    f: Function,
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
    f: Function,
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
    f: Function,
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
    f: [Function; 4],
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
        let want = std::env::var("ASTRAL_MMA_VARIANT").ok();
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
        std::env::var("ASTRAL_MMA_BLOCKS_PER_SM").ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0).unwrap_or(8)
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

/// Weight types handled by the general GEMV (`gemv.cu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemvType {
    F32,
    Bf16,
    /// Repacked Q8_0 (`astral_quant::repack_q8_0`).
    Q8_0,
    /// Repacked NVFP4 (`astral_quant::repack_nvfp4`).
    Nvfp4,
    /// Q4-17Q H2a: raw GGUF IQ blocks (256 elements a block, no aux plane; `astral_quant::iq` decodes them), routed
    /// experts only: [`Gemv::launch_ids`] and the paths that fall back to it.
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
}

impl GemvType {
    fn idx(self) -> usize {
        self as usize
    }

    /// Bytes per row in the value plane and in the auxiliary (scale) plane.
    pub fn row_bytes(self, k: u32) -> (usize, usize) {
        let k = k as usize;
        match self {
            GemvType::F32 => (4 * k, 0),
            GemvType::Bf16 => (2 * k, 0),
            GemvType::Q8_0 => (k, k / 32 * 2),
            GemvType::Nvfp4 => (k / 2, k / 16),
            t => (k / 256 * t.iq_block_bytes().unwrap_or(0), 0),
        }
    }

    /// Bytes of one 256-element block of an IQ type; None for the others.
    pub fn iq_block_bytes(self) -> Option<usize> {
        Some(match self {
            GemvType::Iq1M => 56,
            GemvType::Iq2Xxs => 66,
            GemvType::Iq2Xs => 74,
            GemvType::Iq2S => 82,
            GemvType::Iq3Xxs => 98,
            GemvType::Iq3S => 110,
            _ => return None,
        })
    }

    /// The IQ type of a GGUF tensor type, if the experts can use it.
    pub fn from_iq(t: astral_quant::GgmlType) -> Option<Self> {
        use astral_quant::GgmlType as G;
        Some(match t {
            G::Iq1M => GemvType::Iq1M,
            G::Iq2Xxs => GemvType::Iq2Xxs,
            G::Iq2Xs => GemvType::Iq2Xs,
            G::Iq2S => GemvType::Iq2S,
            G::Iq3Xxs => GemvType::Iq3Xxs,
            G::Iq3S => GemvType::Iq3S,
            _ => return None,
        })
    }

    fn k_multiple(self) -> u32 {
        match self {
            GemvType::F32 | GemvType::Bf16 => 4,
            GemvType::Q8_0 => 32,
            GemvType::Nvfp4 => 64,
            _ => 256,
        }
    }
}

/// One weight matrix, or a stack of `n_mats` equally shaped matrices (MoE experts), on the GPU.
pub struct GemvMatrix {
    pub ty: GemvType,
    pub n: u32,
    pub k: u32,
    pub n_mats: u32,
    pub qs: DeviceBuffer<u8>,
    pub aux: DeviceBuffer<u8>,
    /// Optional per-matrix output scale (NVFP4 experts' `.scale` tensors).
    pub mat_scale: Option<DeviceBuffer<f32>>,
    /// NVFP4 only: the tensor-core fragment layout (values, scales) of
    /// `astral_quant::nvfp4_frag_layout`, for the prefill GEMM [`Gemv::launch_mma5`].
    pub frag: Option<(DeviceBuffer<u8>, DeviceBuffer<u8>)>,
    /// NVFP4 layout holding MXFP4 data: the native E8M0 scales (K/32 per row). When set, decode
    /// reads `qs` with these instead of `aux` (exact to the checkpoint, ~5.6% fewer bytes).
    pub mx_scale: Option<DeviceBuffer<u8>>,
    /// Q4-21 (`ASTRAL_Q4_DENSE=q8b`): a Q8_0 matrix whose four block scales in every 128 values of k are equal, so the int8
    /// dense GEMM may add four blocks in int32 before scaling ([`Gemv::launch_q8_s8_l`]).
    pub b128: bool,
    /// L1 (v3.0.427, `ASTRAL_Q4_HEAD=nvfp4`): an NVFP4 matrix whose `qs` / `aux` hold the tensor-core tiles of
    /// [`astral_quant::nvfp4_head_tiles`]; [`Gemv::launch`] and [`Gemv::launch_ids`] run gemv.cu `astral_gemv_nvfp4_tc`.
    pub tc_head: bool,
    /// L1 (v3.0.428, `ASTRAL_Q4_HEAD=hybrid`): an LM head held in two parts ([`GemvMatrix::upload_head_split`]); `qs` / `aux`
    /// are then empty placeholders and [`Gemv::launch`] / [`Gemv::launch_ids`] run both parts and scatter them.
    pub split: Option<Box<SplitHead>>,
    /// L4 (v3.0.435, `ASTRAL_Q4_DENSE_Q6`): a Q8_0 matrix (`n_mats` 1) whose values are six-bit and `qs` holds them packed
    /// ([`GemvMatrix::upload_q6`]; gemv.cu `q6_unpack8`): decode reads the packed rows, the prefill GEMMs a Q8_0 copy unpacked
    /// into a per-stream workspace ([`Gemv::q6_planes`]). Every product sums what it sums for the same values in Q8_0.
    pub q6: bool,
}

impl GemvMatrix {
    /// Whether `qs` / `aux` hold the rows of `ty` as its kernels read them: not a two-part or tensor-core LM head (those run
    /// only through [`Gemv::launch`] and [`Gemv::launch_ids`]). The six-bit rows of [`GemvMatrix::q6`] are checked apart.
    fn plain_rows(&self) -> bool {
        self.split.is_none() && !self.tc_head
    }
}

/// L1 (v3.0.428, `ASTRAL_Q4_HEAD=hybrid`): the rows `rows` (strictly increasing token ids) of an LM head in Q8_0 (`q8`) and
/// every other row, in increasing order, in tensor-core NVFP4 (`nv`). A launch of up to 8 tokens runs `q8` into `ya` and `nv`
/// into `yb`, then gemv.cu `astral_gemv_head_scatter` writes both to the token order (`map`: `rows`, then the others).
pub struct SplitHead {
    pub q8: GemvMatrix,
    pub nv: GemvMatrix,
    pub rows: Vec<u32>,
    map: DeviceBuffer<i32>,
    ya: DeviceBuffer<f32>,
    yb: DeviceBuffer<f32>,
}

/// Tokens a [`SplitHead`] launch holds in its buffers (more run in groups of this many).
const SPLIT_SLOTS: u32 = 8;

impl GemvMatrix {
    /// Uploads repacked planes. `qs`/`aux` hold all `n_mats` matrices back to back.
    #[allow(clippy::too_many_arguments)]
    pub fn upload(ctx: &std::sync::Arc<astral_gpu::Context>, ty: GemvType, n: u32, k: u32, n_mats: u32, qs: &[u8], aux: &[u8], mat_scale: Option<&[f32]>) -> Result<Self> {
        let (rq, ra) = ty.row_bytes(k);
        let (mats, rows) = (n_mats as usize, n as usize);
        if n == 0 || n_mats == 0 || k == 0 || !k.is_multiple_of(ty.k_multiple()) {
            return Err(invalid(format!("gemv matrix: k {k} must be a positive multiple of {} for {ty:?}", ty.k_multiple())));
        }
        if qs.len() != mats * rows * rq || aux.len() != mats * rows * ra || mat_scale.is_some_and(|m| m.len() != mats) {
            return Err(invalid(format!("gemv matrix {ty:?} n{n} k{k} x{n_mats}: plane sizes qs {} aux {} do not match", qs.len(), aux.len())));
        }
        // Q4-21: IQ planes carry 16 zero bytes past the last block: astral_gemm_*_s8_t128r copies whole 4-byte words from the
        // one holding a block's first byte, so the last row's copy runs up to 6 bytes past it.
        let qs = if ty.iq_block_bytes().is_some() {
            let mut b = DeviceBuffer::zeroed(ctx, qs.len() + 16)?;
            b.copy_prefix_from_slice(qs)?;
            b
        } else {
            DeviceBuffer::from_slice(ctx, qs)?
        };
        Ok(Self {
            ty,
            n,
            k,
            n_mats,
            qs,
            aux: DeviceBuffer::from_slice(ctx, aux)?,
            mat_scale: mat_scale.map(|m| DeviceBuffer::from_slice(ctx, m)).transpose()?,
            frag: None,
            mx_scale: None,
            b128: false,
            q6: false,
            tc_head: false,
            split: None,
        })
    }

    /// L4 (v3.0.435): a six-bit dense matrix: `packed` [n][3 k / 4] as [`astral_quant::pack_q6_rows`] writes it, `aux` the Q8_0
    /// block scales [n][k / 32] (f16); k % 32 == 0.
    pub fn upload_q6(ctx: &std::sync::Arc<astral_gpu::Context>, n: u32, k: u32, packed: &[u8], aux: &[u8]) -> Result<Self> {
        let (rows, kk) = (n as usize, k as usize);
        if n == 0 || k == 0 || !k.is_multiple_of(32) || packed.len() != rows * (3 * kk / 4) || aux.len() != rows * (kk / 32 * 2) {
            return Err(invalid(format!("gemv q6 matrix n{n} k{k}: planes {} / {} bytes", packed.len(), aux.len())));
        }
        Ok(Self {
            ty: GemvType::Q8_0,
            n,
            k,
            n_mats: 1,
            qs: DeviceBuffer::from_slice(ctx, packed)?,
            aux: DeviceBuffer::from_slice(ctx, aux)?,
            mat_scale: None,
            frag: None,
            mx_scale: None,
            b128: false,
            tc_head: false,
            split: None,
            q6: true,
        })
    }

    /// L1 (v3.0.427, `ASTRAL_Q4_HEAD=nvfp4`): NVFP4 planes (`qs` [n][k / 2], `aux` [n][k / 16] as [`GemvMatrix::upload`] takes
    /// them, k % 64 == 0) uploaded as the tensor-core tiles of [`astral_quant::nvfp4_head_tiles`], with matrix factor `mat_scale`.
    pub fn upload_head_tc(ctx: &std::sync::Arc<astral_gpu::Context>, n: u32, k: u32, qs: &[u8], aux: &[u8], mat_scale: f32) -> Result<Self> {
        if n == 0 || !k.is_multiple_of(64) {
            return Err(invalid(format!("gemv nvfp4 tc matrix: n {n} k {k} (k a positive multiple of 64)")));
        }
        let (tq, ts) = astral_quant::nvfp4_head_tiles(qs, aux, n as usize, k as usize)?;
        Ok(Self {
            ty: GemvType::Nvfp4,
            n,
            k,
            n_mats: 1,
            qs: DeviceBuffer::from_slice(ctx, &tq)?,
            aux: DeviceBuffer::from_slice(ctx, &ts)?,
            mat_scale: Some(DeviceBuffer::from_slice(ctx, &[mat_scale])?),
            frag: None,
            mx_scale: None,
            b128: false,
            q6: false,
            tc_head: true,
            split: None,
        })
    }

    /// L1 (v3.0.428, `ASTRAL_Q4_HEAD=hybrid`): an LM head of `vocab` rows from its two parts: `q8` holds the rows `rows`
    /// (strictly increasing), `nv` (an [`GemvMatrix::upload_head_tc`] matrix) every other row in increasing order.
    pub fn upload_head_split(ctx: &std::sync::Arc<astral_gpu::Context>, vocab: u32, q8: GemvMatrix, nv: GemvMatrix, rows: Vec<u32>) -> Result<Self> {
        let k = q8.k;
        if q8.ty != GemvType::Q8_0
            || q8.n_mats != 1
            || !nv.tc_head
            || nv.k != k
            || q8.n as usize != rows.len()
            || q8.n + nv.n != vocab
            || !rows.windows(2).all(|w| w[0] < w[1])
            || rows.last().is_some_and(|&r| r >= vocab)
        {
            return Err(invalid(format!("split head: {} Q8_0 rows ({} ids) and {} NVFP4 rows of k {} / {} for {vocab} rows", q8.n, rows.len(), nv.n, k, nv.k)));
        }
        let mut in_q8 = vec![false; vocab as usize];
        for &r in &rows {
            in_q8[r as usize] = true;
        }
        let map: Vec<i32> = rows.iter().map(|&r| r as i32).chain((0..vocab).filter(|&r| !in_q8[r as usize]).map(|r| r as i32)).collect();
        let s = SPLIT_SLOTS as usize;
        let split = SplitHead { map: DeviceBuffer::from_slice(ctx, &map)?, ya: DeviceBuffer::zeroed(ctx, s * q8.n as usize)?, yb: DeviceBuffer::zeroed(ctx, s * nv.n as usize)?, q8, nv, rows };
        Ok(Self {
            ty: GemvType::Q8_0,
            n: vocab,
            k,
            n_mats: 1,
            qs: DeviceBuffer::zeroed(ctx, 1)?,
            aux: DeviceBuffer::zeroed(ctx, 1)?,
            mat_scale: None,
            frag: None,
            mx_scale: None,
            b128: false,
            q6: false,
            tc_head: false,
            split: Some(Box::new(split)),
        })
    }

    /// L1 (v3.0.427): the row-major NVFP4 planes and the matrix factor of a [`GemvMatrix::upload_head_tc`] matrix.
    pub fn head_tc_planes(&self) -> Result<(Vec<u8>, Vec<u8>, f32)> {
        if !self.tc_head {
            return Err(invalid(format!("head_tc_planes: a {:?} matrix without tensor-core tiles", self.ty)));
        }
        let (qs, aux) = astral_quant::nvfp4_head_untile(&self.qs.to_vec()?, &self.aux.to_vec()?, self.n as usize, self.k as usize)?;
        let s = self.mat_scale.as_ref().map(|b| b.to_vec()).transpose()?.and_then(|v| v.first().copied()).unwrap_or(1.0);
        Ok((qs, aux, s))
    }

    pub fn bytes(&self) -> usize {
        let split = self.split.as_ref().map_or(0, |s| s.q8.bytes() + s.nv.bytes() + s.map.bytes() + s.ya.bytes() + s.yb.bytes());
        self.qs.bytes() + self.aux.bytes() + self.frag.as_ref().map_or(0, |(f, s)| f.bytes() + s.bytes()) + self.mx_scale.as_ref().map_or(0, |b| b.bytes()) + split
    }

    /// Adds the prefill fragment layout of an NVFP4 matrix from its host planes (`qs`, `aux` as
    /// given to [`GemvMatrix::upload`]).
    pub fn add_frag(&mut self, ctx: &std::sync::Arc<astral_gpu::Context>, qs: &[u8], aux: &[u8]) -> Result<()> {
        if self.ty != GemvType::Nvfp4 {
            return Err(invalid(format!("add_frag: {:?} is not NVFP4", self.ty)));
        }
        let (f, s) = astral_quant::nvfp4_frag_layout(qs, aux, self.n as usize, self.k as usize, self.n_mats as usize)?;
        self.frag = Some((DeviceBuffer::from_slice(ctx, &f)?, DeviceBuffer::from_slice(ctx, &s)?));
        Ok(())
    }
}

/// Q4-21: dynamic shared memory of `astral_gemm_q8_0_s8_k{ks}`: two stages of 128 activation and 128 weight rows of 32 ks + 16
/// bytes, and their 2 x ks x 128 activation and weight scales.
/// Q4-21: dynamic shared memory of `astral_gemm_q8_0_s8_lw4`: two stages of 128 + 128 rows of 144 bytes, 128 x 4 f32 and 128 x 4 f16
/// scales per stage.
/// `astral_gemv_bf16_st`: the most dynamic shared memory it takes (2 rows of K <= 24,576 BF16 values).
const BF16_ST_MAX_SMEM: u32 = 2 * 24_576 * 2;
/// L4 (v3.0.478): `astral_gemv_q6_mma_p`'s stages (gemv.cu `Q6P_STAGES`), its dynamic shared memory at 8 tokens (a stage: 16 rows
/// of 208 bytes and 8 tokens' x of 1056; then the 8 warps' sums) and the row blocks below which [`Gemv::launch_q6_mma`] takes it
/// (window v1w1/v1w2: fewer blocks than two an SM gain, 768- and 616-block matrices do not).
const Q6P_STAGES: u32 = 4;
const Q6P_MAX_SMEM: u32 = Q6P_STAGES * (16 * 208 + 8 * 1056) + 8 * 16 * 8 * 4;
const Q6P_MAX_BLOCKS: u32 = 256;
const S8W4_SMEM: u32 = 2 * 256 * 144 + 2 * 128 * 16 + 2 * 128 * 8;
/// L4 (v3.0.435): the most rows a six-bit int8 GEMM runs on the packed rows ([`Gemv::launch_q8_s8_l`]); larger ones unpack first.
const Q6_S8_FUSED_ROWS: u32 = 1024;
/// Q4-21: dynamic shared memory of `astral_gemm_q8_0_s8_lwn`: two stages of 128 activation and 256 weight rows of 80 bytes, 128 x 4 f32
/// and 256 x 4 f16 scales per chunk buffer.
const S8LWN_SMEM: u32 = 2 * 128 * 80 + 2 * 256 * 80 + 2 * 128 * 16 + 2 * 256 * 8;
/// `astral_gemm_bf16_f16_mw`: two stages of 32 + 320 rows of `GL_LD` (40) halves.
const BF16_MW_SMEM: u32 = 2 * (32 + 320) * 40 * 2;
/// `astral_gemm_*_s8_t256w` / `_t256s`: the activation tiles, two stages of 256 rows of `IS8_LD` (80) bytes.
const IQ_T256_SMEM: u32 = 2 * 256 * 80;
/// `astral_gemm_bf16_f16_mw3`: two stages of 32 f16 rows and three of 320 BF16 rows, `GL_LD` (40) halves each.
const BF16_MW3_SMEM: u32 = (2 * 32 + 3 * 320) * 40 * 2;
/// Q4-21: one stage of `astral_gemm_q8_0_s8_lws{3,4}`: 128 + 128 rows of 80 bytes, 128 x 2 f32 and 128 x 2 f16 scales.
const S8WS_STAGE: u32 = 2 * 128 * 80 + 128 * 8 + 128 * 4;

fn s8_ks_smem(ks: u32) -> u32 {
    2 * 256 * (32 * ks + 16) + 2 * ks * 256 * 4
}

/// Q4-21: dynamic shared memory of `astral_gemm_q8_0_s8_g{kg}`: the rows of [`s8_ks_smem`] and one scale per row per stage.
fn s8_g_smem(kg: u32) -> u32 {
    2 * 256 * (32 * kg + 16) + 2 * 256 * 4
}

/// `astral_gemv_{f32,bf16,q8_0,nvfp4}(qs, aux, x, y, N, K, mat_qs, mat_aux, x_stride, ids, mat_scale, n_mats)`.
pub struct Gemv {
    /// [`GemvType`]'s order: f32, bf16, q8_0, nvfp4, then the six IQ types (Q4-17Q H2a).
    f: [Function; 10],
    /// L1 (v3.0.427): `astral_gemv_nvfp4_tc` for [`GemvMatrix::tc_head`] matrices.
    head_tc: Function,
    head_scatter: Function,
    /// int8-activation (dp4a) kernels for Q8_0 and NVFP4, and the activation quantiser.
    fq: [Function; 2],
    fq_r1: Function,
    /// Shared-memory NVFP4 GEMV, 1 / 2 / 4 rows per warp.
    fq_s: [Function; 3],
    fq_long: [Function; 2],
    fq_mx: Function,
    fq_mx_w: [Function; 2],
    quant: Function,
    /// Block-per-row F32 / BF16 kernels for short, wide matrices.
    rb: [Function; 2],
    multi: Function,
    /// [`Gemv::launch_q_multi_t`] for 2..=8 tokens (index T - 2).
    multi_t: Vec<Function>,
    multi_mma: Function,
    /// Small batches (2..=8 tokens) on tensor cores rather than dp4a ([`Gemv::small_mma`]).
    small_mma: bool,
    items: [Function; 2],
    /// K25: the decode (one row per item) form of the NVFP4 `items` kernel.
    items1: Function,
    mma: [Function; 2],
    mma2: [Function; 2],
    mma3: [Function; 2],
    /// Q4-17Q H2b step 2: `astral_gemm_<iq>_mma` in [`GemvType`]'s IQ order (f16 activations only).
    mma_iq: [Function; 6],
    /// Q4-21: `astral_gemm_{iq2_xxs,iq3_xxs,iq3_s}_s8` and whether [`Gemv::launch_mma`] runs those IQ experts on them
    /// (`ASTRAL_Q4_IQ_S8=1`, opt-in: int8 activations).
    iq_s8_fn: [Function; 3],
    iq_s8: bool,
    /// Q4-21 (ASTRAL_Q4_IQ_T128=1): the IQ int8 kernels over work items of up to 128 tokens ([`Gemv::iq_s8_tok`]).
    iq_s8_t128_fn: [Function; 3],
    iq_t128: bool,
    /// Q4-21 (ASTRAL_Q4_IQ_RAW=1, with ASTRAL_Q4_IQ_T128): `astral_gemm_*_s8_t128r`, the raw blocks copied to shared memory by
    /// coalesced cp.async before decoding (the same bits).
    iq_s8_t128r_fn: [Function; 6],
    iq_raw: bool,
    /// Q4-21 (`ASTRAL_Q4_IQ_W8=1`, with IQ_RAW): `astral_gemm_*_s8_t128w`, the t128r kernels on 8 warps (256 threads; the same bits).
    iq_s8_t128w_fn: [Function; 6],
    /// L4 (`ASTRAL_Q4_PF_Y16`): the t128w kernels storing y in f16 ([`Gemv::launch_mma_y16`]).
    iq_s8_t128wh_fn: [Function; 6],
    iq_w8: bool,
    /// Q4-21 (`ASTRAL_Q4_IQ_SWQ`): `astral_gemm_*_s8_t128s`, t128w on a gate_up matrix with SwiGLU + quantise in the epilogue.
    iq_s8_t128s_fn: [Function; 6],
    /// Q4-21 (`ASTRAL_Q4_IQ_T256=1`, with IQ_W8): `astral_gemm_*_s8_t256w` / `_t256s`, the t128w / t128s kernels over items of up to
    /// 256 tokens on 16 warps (activation tiles in dynamic shared memory; the same bits), and whether they are on.
    iq_s8_t256w_fn: [Function; 6],
    iq_s8_t256s_fn: [Function; 6],
    iq_t256: bool,
    /// Q4-21 (`ASTRAL_Q4_IQ_LB=1`, opt-in, P1; with IQ_S8, IQ_T128 and IQ_RAW): IQ2_XS, IQ2_S and IQ1_M also take the raw-block int8
    /// kernels (indexes 3 - 5 of the t128r / t128w / t128s lists; a scale per 16 weights, two k16 mma per 32-group).
    iq_lb: bool,
    /// Q4-17Q H2b step 2 (default on; `ASTRAL_Q4_IQ_MMA=0` turns it off): whether P1 prefill runs IQ experts on
    /// [`Gemv::launch_mma`] (lossy, as P1) rather than the sorted GEMV.
    iq_mma: bool,
    mma4: Function,
    mma4_situ: Function,
    mma5: Function,
    wgmma: Function,
    wgmma2: Function,
    zero: Function,
    sum_splits: Function,
    /// K22-E: dense Q8_0 prefill GEMM on the 128 x 128 tile.
    q8_mma4: Function,
    /// K22-N2: the f16-accumulating forms of `mma4` and `mma4_situ` (used when `f16acc` is set) and of `q8_mma4`
    /// (used when `f16acc_q8` is set).
    mma4h: Function,
    mma4h_situ: Function,
    q8_mma4h: Function,
    /// K22-N2c: `mma4h` / `mma4h_situ` flushing every 32 k, used when `f16acc_fp4_32` is set (ASTRAL_F16ACC=fp4h32).
    mma4h32: Function,
    mma4h32_situ: Function,
    f16acc: bool,
    f16acc_q8: bool,
    f16acc_fp4_32: bool,
    /// Workspace for deterministic split-K in [`Gemv::launch_mma`] ([`Gemv::reserve_split_workspace`]).
    split_ws: Option<astral_gpu::DeviceBuffer<f32>>,
    /// [`Gemv::set_launch_invariant`].
    launch_invariant: bool,
    /// PW-04: the shared-matrix BF16 kernels, 2 / 4 / 8 slots per warp, and when they are used ([`Gemv::set_shared_rows`]).
    shared: [Function; 3],
    /// Q4-17a2: the same for Q8_0 with f32 activations (`astral_gemv_q8_0_x{2,4,8}`).
    shared_q8: [Function; 3],
    /// Q4-17V: `astral_gemv_q8_0_x{2,4,8}r{2,4}` (2 and 4 rows per warp), used for matrices of at least `q8_rows_min_n`
    /// rows when `q8_rows` is 2 or 4 (`ASTRAL_Q8_WARP_ROWS`, default 1; `ASTRAL_Q8_WARP_ROWS_MIN_N`, default 4096).
    shared_q8_r: [[Function; 3]; 2],
    /// L4 (v3.0.435): the six-bit forms of `f[2]`, `shared_q8` and `shared_q8_r` (`astral_gemv_q6{,_x*,_x*r*}`), the unpack
    /// `astral_q6_to_q8`, and the per-stream Q8_0 workspaces of [`Gemv::q6_planes`].
    f_q6: Function,
    shared_q6: [Function; 3],
    shared_q6_r: [[Function; 3]; 2],
    q6_to_q8: Function,
    q6_ws: std::sync::Mutex<Vec<(usize, DeviceBuffer<u8>)>>,
    q6_cap: std::sync::atomic::AtomicUsize,
    q8_rows: u32,
    q8_rows_min_n: u32,
    /// Q4-19: warps per block of the one-warp-per-row launches that would fill fewer than 128 blocks
    /// (`ASTRAL_GEMV_NARROW` 1, 2 or 4; 0, the default, keeps 8). A row's lanes and sums do not depend on the block.
    narrow: u32,
    /// Q4-21 (`ASTRAL_Q4_GEMV_ST=1`): one-warp-per-row BF16 GEMVs through `astral_gemv_bf16_st` (2 rows per block, the rows copied
    /// whole into shared memory first; the same bits) when K % 8 == 0 and 2 K x 2 bytes fit.
    bf16_st_fn: Function,
    bf16_st: bool,
    /// Q4-19c: `astral_gemv_{bf16,q8_0}_ilp` (four strides' loads issued together, the same bits) for the one-warp-per-row
    /// launches when `ilp` (`ASTRAL_GEMV_ILP=1`).
    f_ilp: [Function; 2],
    ilp: bool,
    shared_rows: u32,
    shared_min_n: u32,
    /// Q4-14b: `astral_gemv_nvfp4_grouped` and whether [`Gemv::launch_ids_grouped`] uses it ([`Gemv::set_moe_group`]).
    grouped: Function,
    moe_group: bool,
    /// Q4-14c: `astral_moe_sort_slots`, `astral_gemv_nvfp4_sorted` and whether the MoE uses them ([`Gemv::set_moe_sort`]).
    sort_slots: Function,
    sorted: Function,
    /// Q4-17Q H2b step 1: `astral_gemv_<iq>_grouped` / `_sorted` in [`GemvType`]'s IQ order (bits of `astral_gemv_<iq>`).
    grouped_iq: [Function; 6],
    /// L1 (v3.0.421): `astral_gemv_<iq>_mrx{0,1,2}` and whether [`Gemv::launch_ids_grouped`] uses them (`ASTRAL_Q4_IQ_MRX=1`).
    grouped_iq_mrx: [[Function; 3]; 6],
    iq_mrx: bool,
    /// L1 (v3.0.425, B class): `astral_gemv_iq3_xxs_dq` / `_iq3_s_dq` and whether the MoE may use them (`ASTRAL_Q4_IQ_DQ=1`).
    dq_iq: [Function; 2],
    iq_dq: bool,
    /// L4 (v3.0.436, A class): `astral_gemv_iq3_s_dq3{a,b,c}` (the dq bits, fewer instructions) and whether
    /// [`Gemv::launch_ids_dq`] uses them for IQ3_S (`ASTRAL_Q4_IQ_DQ3=1`).
    dq3_iq3s: [Function; 3],
    iq_dq3: bool,
    /// L4 (v3.0.441, A class): `astral_gemv_iq3_xxs_dq3{a,b,c}` (the dq bits, fewer instructions) and whether
    /// [`Gemv::launch_ids_dq`] uses them for IQ3_XXS (`ASTRAL_Q4_IQ_DQ3X=1`).
    dq3_iq3xxs: [Function; 3],
    iq_dq3x: bool,
    sorted_iq: [Function; 6],
    moe_sort: bool,
    /// Q4-14d: `astral_gemm_bf16_tf32`, `astral_moe_mma_items` and which P1 prefill paths are on ([`Gemv::set_p1_prefill`]).
    tf32: Function,
    tf32_s: Function,
    /// Q4-17a: `astral_gemm_q8_0_tf32` (and `_s`), [`Gemv::launch_tf32`] for a Q8_0 matrix.
    tf32q: Function,
    tf32q_s: Function,
    /// M4-C: `astral_gemm_q8_0_f16` (and `_s`), and whether [`Gemv::launch_tf32`] takes them for a Q8_0 matrix
    /// ([`Gemv::set_q8_f16`]).
    f16q: Function,
    f16q_s: Function,
    /// L4 (v3.0.435): `astral_gemm_q6_f16{,_s}`, the f16 GEMMs on six-bit rows (no unpacked copy).
    f16q6: [Function; 2],
    /// L4 (v3.0.442, B class): `astral_gemv_q6_mma`, six-bit dense rows on tensor cores for launches of at most 8 tokens.
    q6_mma: Function,
    /// L4 (v3.0.443, `ASTRAL_Q4_Q6MMA_WIDE=1`): `astral_gemv_q6_mma16` / `_mma32` (16 / 32 warps) for matrices of few row blocks.
    q6_mma_w: [Function; 2],
    q6_mma_wide: bool,
    /// L4 (v3.0.445, B class): `astral_gemv_bf16_mma`, bf16 rows on tensor cores for launches of at most 8 tokens.
    bf16_mma: Function,
    /// L4 (v3.0.446, A class, `ASTRAL_Q4_MMA_STAGE=1`): `astral_gemv_q6_mma_st` / `astral_gemv_bf16_mma_st`, the same sums with the
    /// rows staged through shared memory.
    q6_mma_st: Function,
    bf16_mma_st: Function,
    mma_stage: bool,
    /// L4 (v3.0.478, A class, `ASTRAL_Q4_Q6MMA_PIPE=1`): `astral_gemv_q6_mma_p`, the 8-warp form's bits with the rows and x staged
    /// [`Q6P_STAGES`] chunks deep, for matrices of fewer than [`Q6P_MAX_BLOCKS`] row blocks.
    q6_mma_p: Function,
    q6_mma_pipe: bool,
    q8_f16: bool,
    /// Q4-21: `astral_gemm_q8_0_f16_l` (128 x 128 tiles, the same bits as `astral_gemm_q8_0_f16`) and whether f16 launches of at
    /// least 256 rows take it (`ASTRAL_Q4_GEMM_L=1`, opt-in).
    f16q_l: Function,
    q8_l: bool,
    /// Q4-21: `astral_gemm_bf16_f16_l` and whether BF16 launches of more than 16 rows take it (`ASTRAL_Q4_BF16_L=1`, opt-in,
    /// P1: f16 mma instead of TF32).
    bf16_l_fn: Function,
    bf16_l: bool,
    /// Q4-21: `astral_gemm_bf16_f16_m` (64 x 64 tiles, the same bits) and whether those BF16_L launches whose 128 x 128 grid has
    /// fewer than 128 blocks take it (`ASTRAL_Q4_BF16_M=1`, opt-in).
    bf16_m_fn: Function,
    bf16_m: bool,
    /// Q4-21: `astral_gemm_q8_0_s8_l` and whether Q8_0 launches of at least 256 rows and 1,024 outputs take it
    /// (`ASTRAL_Q4_DENSE_S8=1`, opt-in, P1: int8 activations, P0's bits), with the activations' workspace
    /// ([`Gemv::reserve_s8_workspace`]: the planes and the values they hold).
    s8_l_fn: Function,
    /// Q4-21 (`ASTRAL_Q4_S8_SC=1`): `astral_gemm_q8_0_s8_lc`, s8_l with the scales of eight stages read at once (same bits; K % 256).
    s8_lc_fn: Function,
    s8_sc: bool,
    /// Q4-21 (`ASTRAL_Q4_S8_LW=1` / `2` / `4`): `astral_gemm_q8_0_s8_lw` / `_lw2` (128 registers) / `_lw4` (128-byte runs,
    /// dynamic shared memory), s8_lc with 64- or 128-byte row runs per stage (same bits; K % 256); 0 = off.
    s8_lw_fn: [Function; 3],
    /// L4 (v3.0.435): `astral_gemm_q6_s8_lw`, `s8_lw_fn[0]` on six-bit rows (no unpacked copy).
    s8_lw_q6: Function,
    /// Q4-21 (`ASTRAL_Q4_S8_LW=5` / `6`): `astral_gemm_q8_0_s8_lwn`, s8_lw on 128 x 256 tiles (the same bits), for n >= 2048 (5) or every n (6).
    s8_lwn_fn: Function,
    s8_lw: u8,
    /// Q4-21 (`ASTRAL_Q4_S8_LWS=3` / `4`, with `S8_LW=1`): `astral_gemm_q8_0_s8_lws3` / `_lws4`, s8_lw with a 3- / 4-stage cp.async
    /// pipeline (dynamic shared memory; same bits; K % 256); 0 = off.
    s8_lws_fn: [Function; 2],
    s8_lws: u8,
    dense_s8: bool,
    /// Q4-21: `astral_gemm_q8_0_s8_k2` / `_k4` and the Q8_0 blocks per pipeline stage [`Gemv::launch_q8_s8_l`] uses
    /// (`ASTRAL_Q4_S8_KS`: 1, the default, keeps `astral_gemm_q8_0_s8_l`; the same bits).
    s8_k_fn: [Function; 2],
    s8_ks: u32,
    /// Q4-21: `astral_gemm_q8_0_s8_g2` / `_g4` and `astral_quantize_x_q8_b128` for b128 matrices
    /// ([`GemvMatrix::b128`]), and the blocks per int32 sum (`ASTRAL_Q4_S8_G`: 4, the default, or 2).
    s8_g_fn: [Function; 2],
    quant_b128: Function,
    /// Q4-21 diagnostic: `astral_bench_mma` ([`Gemv::bench_mma`]).
    bench_mma_fn: Function,
    s8_g: u32,
    s8_ws: std::sync::Mutex<Option<(QAct, usize)>>,
    /// Q4-21 (`ASTRAL_Q4_MIX_Q`): counts the fills of `s8_ws`, so that [`Gemv::launch_s8_filled`] can tell its fill was not replaced.
    s8_fills: std::sync::atomic::AtomicU64,
    /// Q4-21 (`ASTRAL_Q4_MIX_Q`): `astral_q4_hc_mix_mma{,2}{,n}q`, indexed `2 * norm + mix2`.
    hc_mix_mma_q: [Function; 4],
    /// Q4-21: `astral_q4_hc_mix_mma` ([`Gemv::hc_mix_mma`]).
    hc_mix_mma: Function,
    /// Q4-21 (`ASTRAL_Q4_HC_MIX2=1`): `astral_q4_hc_mix_mma2`, the same kernel at two blocks per SM (the same bits).
    hc_mix_mma2: Function,
    hc_mix2: bool,
    /// Q4-21 (`ASTRAL_Q4_HC_MIX64=1`): the MIX_Q mix in 64-row blocks (`astral_q4_hc_mix_mma64q` / `_mma64nq`).
    hc_mix64: bool,
    hc_mix_mma64q: [Function; 2],
    /// Q4-21 (`ASTRAL_Q4_HC_LAZY`): `astral_q4_hc_mix_mma_n` / `_mma2n` and `astral_gemm_bf16_f16_mn`, on streams normalised as read.
    hc_mix_mma_n: [Function; 2],
    bf16_mn_fn: Function,
    /// Q4-21 (`ASTRAL_Q4_BF16_MW=1` / `2` / `3`): `astral_gemm_bf16_f16_mw` / `_mwr` (row tiles from the last down) / `_mw3` (3-stage
    /// cp.async weights), bf16_mn with 32 rows x every output (n <= 320) per block (same bits); 0 = off.
    bf16_mw_fn: [Function; 4],
    bf16_mw: u8,
    /// L4 (`ASTRAL_Q4_PF_BF16S` / `ASTRAL_Q4_PF_F16S`): on 16-bit residual streams, `astral_gemm_bf16_f16_mnb` / `_mwb` / `_mwrb` and the
    /// lazy mixes `astral_q4_hc_mix_mma_nb` / `_mma2nb`, `_mma_nqb` / `_mma2nqb` and `_mma64nqb` (BF16), the `h` forms (f16) at
    /// index 1 of the outer arrays ([`Gemv::set_stream_f16`]).
    bf16_mnb_fn: [Function; 2],
    bf16_mwb_fn: [[Function; 2]; 2],
    hc_mix_mma_nb: [[Function; 2]; 2],
    hc_mix_mma_nqb: [[Function; 2]; 2],
    hc_mix_mma64nqb: [Function; 2],
    stream_f16: bool,
    mma_items: Function,
    p1_dense: bool,
    p1_moe: bool,
}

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
const WGMMA2_SMEM: u32 = 3 * 21504;

/// Whether the kernels were built for sm_90a (wgmma).
fn astral_kernels_src_has_sm90a() -> bool {
    crate::BUILT_ARCHS.iter().any(|a| a.contains("90a"))
}

/// Activation rows per [`QItem`] (`NB` in gemv.cu).
pub const QITEM_ROWS: usize = 8;

/// K25: warps per block of `astral_gemm_nvfp4_items1` (its `__launch_bounds__`).
const ITEMS1_WARPS: u32 = 6;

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

/// `struct MultiQ8` of gemv.cu, passed by value.
#[repr(C)]
struct MultiQ8 {
    qs: [DevicePtr; 8],
    aux: [DevicePtr; 8],
    xq: [DevicePtr; 8],
    xd: [DevicePtr; 8],
    y: [DevicePtr; 8],
    n: [u32; 8],
    start: [u32; 9],
    count: u32,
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
    q: DeviceBuffer<i8>,
    d: DeviceBuffer<f32>,
    /// The same activations in f16 (prefill tensor-core GEMM); written only when allocated.
    h: Option<DeviceBuffer<u16>>,
    pub k: u32,
    pub max_slots: u32,
    /// Vectors held by the last [`Gemv::quantize`] (1 = shared by every slot).
    pub slots: u32,
}

impl QAct {
    /// Whether these activations carry the f16 copy that the prefill f16 GEMMs read.
    pub fn has_f16(&self) -> bool {
        self.h.is_some()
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

    /// Host copy of the f16 plane, when kept (tests).
    pub fn f16_to_host(&self) -> Result<Option<Vec<u16>>> {
        self.h.as_ref().map(|h| h.to_vec()).transpose()
    }

    /// Host copies of the int8 values and the per-32 scales (tests and kernel benchmarks).
    pub fn to_host(&self) -> Result<(Vec<i8>, Vec<f32>)> {
        Ok((self.q.to_vec()?, self.d.to_vec()?))
    }

    /// Like [`QAct::new`], also keeping an f16 copy (for [`Gemv::launch_mma`]'s f16 kernels).
    pub fn with_f16(ctx: &std::sync::Arc<astral_gpu::Context>, k: u32, max_slots: u32) -> Result<Self> {
        let mut a = Self::new(ctx, k, max_slots)?;
        a.h = Some(DeviceBuffer::zeroed(ctx, (k * max_slots) as usize)?);
        Ok(a)
    }

    pub fn new(ctx: &std::sync::Arc<astral_gpu::Context>, k: u32, max_slots: u32) -> Result<Self> {
        if k == 0 || !k.is_multiple_of(32) || max_slots == 0 {
            return Err(invalid(format!("qact: k {k} must be a positive multiple of 32")));
        }
        let n = (k * max_slots) as usize;
        Ok(Self { q: DeviceBuffer::zeroed(ctx, n)?, d: DeviceBuffer::zeroed(ctx, n / 32)?, h: None, k, max_slots, slots: 0 })
    }
}

impl Gemv {
    const ROWS_PER_BLOCK: u32 = 8;

    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        let f = |n: &str| reg.function("gemv", n);
        Ok(Self {
            f: [
                f("astral_gemv_f32")?,
                f("astral_gemv_bf16")?,
                f("astral_gemv_q8_0")?,
                f("astral_gemv_nvfp4")?,
                f("astral_gemv_iq1_m")?,
                f("astral_gemv_iq2_xxs")?,
                f("astral_gemv_iq2_xs")?,
                f("astral_gemv_iq2_s")?,
                f("astral_gemv_iq3_xxs")?,
                f("astral_gemv_iq3_s")?,
            ],
            fq: [f("astral_gemv_q8_0_dp4a")?, f("astral_gemv_nvfp4_dp4a")?],
            fq_r1: f("astral_gemv_nvfp4_dp4a_r1")?,
            fq_s: [f("astral_gemv_nvfp4_s1")?, f("astral_gemv_nvfp4_s2")?, f("astral_gemv_nvfp4_s4")?],
            fq_long: [f("astral_gemv_nvfp4_s1u12")?, f("astral_gemv_nvfp4_s1u9")?],
            fq_mx: f("astral_gemv_mx4_s1")?,
            head_tc: f("astral_gemv_nvfp4_tc")?,
            head_scatter: f("astral_gemv_head_scatter")?,
            fq_mx_w: [f("astral_gemv_mx4_w2")?, f("astral_gemv_mx4_w4")?],
            quant: f("astral_quantize_x_q8")?,
            rb: [f("astral_gemv_f32_rowblock")?, f("astral_gemv_bf16_rowblock")?],
            multi: f("astral_gemv_q8_0_multi")?,
            multi_t: (1..=8).map(|t| f(&format!("astral_gemv_q8_0_multi_t{t}"))).collect::<Result<_>>()?,
            multi_mma: f("astral_gemv_q8_0_multi_mma")?,
            small_mma: std::env::var_os("ASTRAL_SMALL_DP4A").is_none(),
            items: [f("astral_gemm_q8_0_items")?, f("astral_gemm_nvfp4_items")?],
            items1: f("astral_gemm_nvfp4_items1")?,
            mma: [f("astral_gemm_q8_0_mma")?, f("astral_gemm_nvfp4_mma")?],
            mma2: [f("astral_gemm_q8_0_mma2")?, f("astral_gemm_nvfp4_mma2")?],
            mma3: [f("astral_gemm_q8_0_mma3")?, f("astral_gemm_nvfp4_mma3")?],
            iq_s8_fn: [f("astral_gemm_iq2_xxs_s8")?, f("astral_gemm_iq3_xxs_s8")?, f("astral_gemm_iq3_s_s8")?],
            iq_s8: matches!(std::env::var("ASTRAL_Q4_IQ_S8").as_deref(), Ok("1")),
            iq_s8_t128_fn: [f("astral_gemm_iq2_xxs_s8_t128")?, f("astral_gemm_iq3_xxs_s8_t128")?, f("astral_gemm_iq3_s_s8_t128")?],
            iq_t128: matches!(std::env::var("ASTRAL_Q4_IQ_T128").as_deref(), Ok("1")),
            iq_s8_t128r_fn: [
                f("astral_gemm_iq2_xxs_s8_t128r")?,
                f("astral_gemm_iq3_xxs_s8_t128r")?,
                f("astral_gemm_iq3_s_s8_t128r")?,
                f("astral_gemm_iq2_xs_s8_t128r")?,
                f("astral_gemm_iq2_s_s8_t128r")?,
                f("astral_gemm_iq1_m_s8_t128r")?,
            ],
            iq_raw: matches!(std::env::var("ASTRAL_Q4_IQ_RAW").as_deref(), Ok("1")),
            iq_s8_t128w_fn: [
                f("astral_gemm_iq2_xxs_s8_t128w")?,
                f("astral_gemm_iq3_xxs_s8_t128w")?,
                f("astral_gemm_iq3_s_s8_t128w")?,
                f("astral_gemm_iq2_xs_s8_t128w")?,
                f("astral_gemm_iq2_s_s8_t128w")?,
                f("astral_gemm_iq1_m_s8_t128w")?,
            ],
            iq_s8_t128wh_fn: [
                f("astral_gemm_iq2_xxs_s8_t128wh")?,
                f("astral_gemm_iq3_xxs_s8_t128wh")?,
                f("astral_gemm_iq3_s_s8_t128wh")?,
                f("astral_gemm_iq2_xs_s8_t128wh")?,
                f("astral_gemm_iq2_s_s8_t128wh")?,
                f("astral_gemm_iq1_m_s8_t128wh")?,
            ],
            iq_s8_t128s_fn: [
                f("astral_gemm_iq2_xxs_s8_t128s")?,
                f("astral_gemm_iq3_xxs_s8_t128s")?,
                f("astral_gemm_iq3_s_s8_t128s")?,
                f("astral_gemm_iq2_xs_s8_t128s")?,
                f("astral_gemm_iq2_s_s8_t128s")?,
                f("astral_gemm_iq1_m_s8_t128s")?,
            ],
            iq_s8_t256w_fn: {
                let a = [
                    f("astral_gemm_iq2_xxs_s8_t256w")?,
                    f("astral_gemm_iq3_xxs_s8_t256w")?,
                    f("astral_gemm_iq3_s_s8_t256w")?,
                    f("astral_gemm_iq2_xs_s8_t256w")?,
                    f("astral_gemm_iq2_s_s8_t256w")?,
                    f("astral_gemm_iq1_m_s8_t256w")?,
                ];
                a.iter().try_for_each(|x| x.set_max_dynamic_shared(IQ_T256_SMEM))?;
                a
            },
            iq_s8_t256s_fn: {
                let a = [
                    f("astral_gemm_iq2_xxs_s8_t256s")?,
                    f("astral_gemm_iq3_xxs_s8_t256s")?,
                    f("astral_gemm_iq3_s_s8_t256s")?,
                    f("astral_gemm_iq2_xs_s8_t256s")?,
                    f("astral_gemm_iq2_s_s8_t256s")?,
                    f("astral_gemm_iq1_m_s8_t256s")?,
                ];
                a.iter().try_for_each(|x| x.set_max_dynamic_shared(IQ_T256_SMEM))?;
                a
            },
            iq_t256: matches!(std::env::var("ASTRAL_Q4_IQ_T256").as_deref(), Ok("1")),
            iq_lb: matches!(std::env::var("ASTRAL_Q4_IQ_LB").as_deref(), Ok("1")),
            iq_w8: matches!(std::env::var("ASTRAL_Q4_IQ_W8").as_deref(), Ok("1")),
            mma_iq: [f("astral_gemm_iq1_m_mma")?, f("astral_gemm_iq2_xxs_mma")?, f("astral_gemm_iq2_xs_mma")?, f("astral_gemm_iq2_s_mma")?, f("astral_gemm_iq3_xxs_mma")?, f("astral_gemm_iq3_s_mma")?],
            mma4: f("astral_gemm_nvfp4_mma4")?,
            mma4_situ: f("astral_gemm_nvfp4_mma4_situ")?,
            mma5: f("astral_gemm_nvfp4_mma5")?,
            wgmma: f("astral_gemm_nvfp4_wgmma")?,
            wgmma2: {
                let fw = f("astral_gemm_nvfp4_wgmma2")?;
                // 3 stages of 21 KB (1024-aligned) of dynamic shared memory; fails harmlessly on
                // GPUs without that much (the kernel is only used on Hopper).
                let _ = fw.set_max_dynamic_shared(WGMMA2_SMEM);
                fw
            },
            zero: f("astral_zero_f32")?,
            sum_splits: f("astral_sum_splits_f32")?,
            q8_mma4: {
                // Two 48 KB blocks per SM need the whole 100 KB carveout (a hint; the driver may pick it anyway).
                let fq = f("astral_gemm_q8_0_mma4")?;
                let _ = fq.set_carveout(100);
                fq
            },
            mma4h: f("astral_gemm_nvfp4_mma4h")?,
            mma4h_situ: f("astral_gemm_nvfp4_mma4h_situ")?,
            mma4h32: f("astral_gemm_nvfp4_mma4h32")?,
            mma4h32_situ: f("astral_gemm_nvfp4_mma4h32_situ")?,
            q8_mma4h: {
                let fq = f("astral_gemm_q8_0_mma4h")?;
                let _ = fq.set_carveout(100);
                fq
            },
            // K22-N2b: ASTRAL_F16ACC=1 turns on both families, =fp4 only NVFP4 (mma4, mma4_situ), =q8 only Q8_0.
            f16acc: std::env::var_os("ASTRAL_F16ACC").is_some_and(|v| v == "1" || v == "fp4"),
            f16acc_q8: std::env::var_os("ASTRAL_F16ACC").is_some_and(|v| v == "1" || v == "q8"),
            // K22-N2c: =fp4h32, NVFP4 only, flushed to f32 every 32 k.
            f16acc_fp4_32: std::env::var_os("ASTRAL_F16ACC").is_some_and(|v| v == "fp4h32"),
            split_ws: None,
            launch_invariant: false,
            shared: [f("astral_gemv_bf16_x2")?, f("astral_gemv_bf16_x4")?, f("astral_gemv_bf16_x8")?],
            shared_q8: [f("astral_gemv_q8_0_x2")?, f("astral_gemv_q8_0_x4")?, f("astral_gemv_q8_0_x8")?],
            shared_q8_r: [
                [f("astral_gemv_q8_0_x2r2")?, f("astral_gemv_q8_0_x4r2")?, f("astral_gemv_q8_0_x8r2")?],
                [f("astral_gemv_q8_0_x2r4")?, f("astral_gemv_q8_0_x4r4")?, f("astral_gemv_q8_0_x8r4")?],
            ],
            f_q6: f("astral_gemv_q6")?,
            shared_q6: [f("astral_gemv_q6_x2")?, f("astral_gemv_q6_x4")?, f("astral_gemv_q6_x8")?],
            shared_q6_r: [[f("astral_gemv_q6_x2r2")?, f("astral_gemv_q6_x4r2")?, f("astral_gemv_q6_x8r2")?], [f("astral_gemv_q6_x2r4")?, f("astral_gemv_q6_x4r4")?, f("astral_gemv_q6_x8r4")?]],
            q6_to_q8: f("astral_q6_to_q8")?,
            q6_ws: std::sync::Mutex::new(Vec::new()),
            q6_cap: std::sync::atomic::AtomicUsize::new(0),
            q8_rows: match std::env::var("ASTRAL_Q8_WARP_ROWS").as_deref() {
                Ok("2") => 2,
                Ok("4") => 4,
                _ => 1,
            },
            q8_rows_min_n: std::env::var("ASTRAL_Q8_WARP_ROWS_MIN_N").ok().and_then(|v| v.parse().ok()).unwrap_or(4096),
            bf16_st_fn: {
                let x = f("astral_gemv_bf16_st")?;
                x.set_max_dynamic_shared(BF16_ST_MAX_SMEM)?;
                x
            },
            bf16_st: matches!(std::env::var("ASTRAL_Q4_GEMV_ST").as_deref(), Ok("1")),
            narrow: match std::env::var("ASTRAL_GEMV_NARROW").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                Ok("4") => 4,
                _ => 0,
            },
            f_ilp: [f("astral_gemv_bf16_ilp")?, f("astral_gemv_q8_0_ilp")?],
            ilp: std::env::var("ASTRAL_GEMV_ILP").is_ok_and(|v| v == "1"),
            shared_rows: 1,
            shared_min_n: 0,
            grouped: f("astral_gemv_nvfp4_grouped")?,
            moe_group: true,
            sort_slots: f("astral_moe_sort_slots")?,
            sorted: f("astral_gemv_nvfp4_sorted")?,
            grouped_iq: [
                f("astral_gemv_iq1_m_grouped")?,
                f("astral_gemv_iq2_xxs_grouped")?,
                f("astral_gemv_iq2_xs_grouped")?,
                f("astral_gemv_iq2_s_grouped")?,
                f("astral_gemv_iq3_xxs_grouped")?,
                f("astral_gemv_iq3_s_grouped")?,
            ],
            grouped_iq_mrx: {
                let v = |t: &str| -> Result<[Function; 3]> { Ok([f(&format!("astral_gemv_{t}_mrx0"))?, f(&format!("astral_gemv_{t}_mrx1"))?, f(&format!("astral_gemv_{t}_mrx2"))?]) };
                [v("iq1_m")?, v("iq2_xxs")?, v("iq2_xs")?, v("iq2_s")?, v("iq3_xxs")?, v("iq3_s")?]
            },
            iq_mrx: matches!(std::env::var("ASTRAL_Q4_IQ_MRX").as_deref(), Ok("1")),
            dq_iq: [f("astral_gemv_iq3_xxs_dq")?, f("astral_gemv_iq3_s_dq")?],
            iq_dq: matches!(std::env::var("ASTRAL_Q4_IQ_DQ").as_deref(), Ok("1")),
            dq3_iq3s: [f("astral_gemv_iq3_s_dq3a")?, f("astral_gemv_iq3_s_dq3b")?, f("astral_gemv_iq3_s_dq3c")?],
            iq_dq3: matches!(std::env::var("ASTRAL_Q4_IQ_DQ3").as_deref(), Ok("1")),
            dq3_iq3xxs: [f("astral_gemv_iq3_xxs_dq3a")?, f("astral_gemv_iq3_xxs_dq3b")?, f("astral_gemv_iq3_xxs_dq3c")?],
            iq_dq3x: matches!(std::env::var("ASTRAL_Q4_IQ_DQ3X").as_deref(), Ok("1")),
            sorted_iq: [
                f("astral_gemv_iq1_m_sorted")?,
                f("astral_gemv_iq2_xxs_sorted")?,
                f("astral_gemv_iq2_xs_sorted")?,
                f("astral_gemv_iq2_s_sorted")?,
                f("astral_gemv_iq3_xxs_sorted")?,
                f("astral_gemv_iq3_s_sorted")?,
            ],
            moe_sort: true,
            iq_mma: !matches!(std::env::var("ASTRAL_Q4_IQ_MMA").as_deref(), Ok("0")),
            tf32: f("astral_gemm_bf16_tf32")?,
            tf32_s: f("astral_gemm_bf16_tf32_s")?,
            tf32q: f("astral_gemm_q8_0_tf32")?,
            tf32q_s: f("astral_gemm_q8_0_tf32_s")?,
            f16q: f("astral_gemm_q8_0_f16")?,
            f16q_s: f("astral_gemm_q8_0_f16_s")?,
            f16q6: [f("astral_gemm_q6_f16")?, f("astral_gemm_q6_f16_s")?],
            q6_mma: f("astral_gemv_q6_mma")?,
            q6_mma_w: [f("astral_gemv_q6_mma16")?, f("astral_gemv_q6_mma32")?],
            q6_mma_wide: matches!(std::env::var("ASTRAL_Q4_Q6MMA_WIDE").as_deref(), Ok("1")),
            bf16_mma: f("astral_gemv_bf16_mma")?,
            q6_mma_st: f("astral_gemv_q6_mma_st")?,
            bf16_mma_st: f("astral_gemv_bf16_mma_st")?,
            mma_stage: matches!(std::env::var("ASTRAL_Q4_MMA_STAGE").as_deref(), Ok("1")),
            q6_mma_p: {
                let x = f("astral_gemv_q6_mma_p")?;
                x.set_max_dynamic_shared(Q6P_MAX_SMEM)?;
                x
            },
            q6_mma_pipe: matches!(std::env::var("ASTRAL_Q4_Q6MMA_PIPE").as_deref(), Ok("1")),
            q8_f16: false,
            f16q_l: f("astral_gemm_q8_0_f16_l")?,
            hc_mix_mma: f("astral_q4_hc_mix_mma")?,
            hc_mix_mma2: f("astral_q4_hc_mix_mma2")?,
            hc_mix_mma_n: [f("astral_q4_hc_mix_mma_n")?, f("astral_q4_hc_mix_mma2n")?],
            bf16_mn_fn: f("astral_gemm_bf16_f16_mn")?,
            bf16_mw_fn: {
                let a = [f("astral_gemm_bf16_f16_mw")?, f("astral_gemm_bf16_f16_mw3")?, f("astral_gemm_bf16_f16_mwr")?, f("astral_gemm_bf16_f16_mw16")?];
                a[0].set_max_dynamic_shared(BF16_MW_SMEM)?;
                a[1].set_max_dynamic_shared(BF16_MW3_SMEM)?;
                a[2].set_max_dynamic_shared(BF16_MW_SMEM)?;
                a[3].set_max_dynamic_shared(BF16_MW_SMEM)?;
                a
            },
            bf16_mw: match std::env::var("ASTRAL_Q4_BF16_MW").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                Ok("3") => 3,
                Ok("4") => 4,
                _ => 0,
            },
            hc_mix2: matches!(std::env::var("ASTRAL_Q4_HC_MIX2").as_deref(), Ok("1")),
            hc_mix64: matches!(std::env::var("ASTRAL_Q4_HC_MIX64").as_deref(), Ok("1")),
            hc_mix_mma64q: [f("astral_q4_hc_mix_mma64q")?, f("astral_q4_hc_mix_mma64nq")?],
            bf16_mnb_fn: [f("astral_gemm_bf16_f16_mnb")?, f("astral_gemm_bf16_f16_mnh")?],
            bf16_mwb_fn: {
                let a = [[f("astral_gemm_bf16_f16_mwb")?, f("astral_gemm_bf16_f16_mwrb")?], [f("astral_gemm_bf16_f16_mwh")?, f("astral_gemm_bf16_f16_mwrh")?]];
                for g in a.iter().flatten() {
                    g.set_max_dynamic_shared(BF16_MW_SMEM)?;
                }
                a
            },
            hc_mix_mma_nb: [[f("astral_q4_hc_mix_mma_nb")?, f("astral_q4_hc_mix_mma2nb")?], [f("astral_q4_hc_mix_mma_nh")?, f("astral_q4_hc_mix_mma2nh")?]],
            hc_mix_mma_nqb: [[f("astral_q4_hc_mix_mma_nqb")?, f("astral_q4_hc_mix_mma2nqb")?], [f("astral_q4_hc_mix_mma_nqh")?, f("astral_q4_hc_mix_mma2nqh")?]],
            hc_mix_mma64nqb: [f("astral_q4_hc_mix_mma64nqb")?, f("astral_q4_hc_mix_mma64nqh")?],
            stream_f16: matches!(std::env::var("ASTRAL_Q4_PF_F16S").as_deref(), Ok("1")),
            q8_l: false,
            bf16_l_fn: f("astral_gemm_bf16_f16_l")?,
            bf16_l: false,
            bf16_m_fn: f("astral_gemm_bf16_f16_m")?,
            bf16_m: matches!(std::env::var("ASTRAL_Q4_BF16_M").as_deref(), Ok("1")),
            s8_l_fn: f("astral_gemm_q8_0_s8_l")?,
            s8_lc_fn: f("astral_gemm_q8_0_s8_lc")?,
            // Two 47 KB blocks per SM need the largest shared-memory carveout.
            s8_lw_q6: f("astral_gemm_q6_s8_lw")?,
            s8_lw_fn: {
                let a = [f("astral_gemm_q8_0_s8_lw")?, f("astral_gemm_q8_0_s8_lw2")?, f("astral_gemm_q8_0_s8_lw4")?];
                a.iter().try_for_each(|x| x.set_carveout(100))?;
                a[2].set_max_dynamic_shared(S8W4_SMEM)?;
                a
            },
            s8_lwn_fn: {
                let x = f("astral_gemm_q8_0_s8_lwn")?;
                x.set_carveout(100)?;
                x.set_max_dynamic_shared(S8LWN_SMEM)?;
                x
            },
            s8_lw: match std::env::var("ASTRAL_Q4_S8_LW").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                Ok("4") => 4,
                Ok("5") => 5,
                Ok("6") => 6,
                _ => 0,
            },
            s8_lws_fn: {
                let a = [f("astral_gemm_q8_0_s8_lws3")?, f("astral_gemm_q8_0_s8_lws4")?];
                a.iter().try_for_each(|x| x.set_carveout(100))?;
                a[0].set_max_dynamic_shared(3 * S8WS_STAGE)?;
                a[1].set_max_dynamic_shared(4 * S8WS_STAGE)?;
                a
            },
            s8_lws: match std::env::var("ASTRAL_Q4_S8_LWS").as_deref() {
                Ok("3") => 3,
                Ok("4") => 4,
                _ => 0,
            },
            s8_sc: matches!(std::env::var("ASTRAL_Q4_S8_SC").as_deref(), Ok("1")),
            dense_s8: false,
            s8_k_fn: [f("astral_gemm_q8_0_s8_k2")?, f("astral_gemm_q8_0_s8_k4")?],
            s8_ks: 1,
            s8_g_fn: [f("astral_gemm_q8_0_s8_g2")?, f("astral_gemm_q8_0_s8_g4")?],
            quant_b128: f("astral_quantize_x_q8_b128")?,
            bench_mma_fn: f("astral_bench_mma")?,
            s8_g: 4,
            s8_ws: std::sync::Mutex::new(None),
            s8_fills: std::sync::atomic::AtomicU64::new(0),
            hc_mix_mma_q: [f("astral_q4_hc_mix_mma_q")?, f("astral_q4_hc_mix_mma2q")?, f("astral_q4_hc_mix_mma_nq")?, f("astral_q4_hc_mix_mma2nq")?],
            mma_items: f("astral_moe_mma_items")?,
            p1_dense: false,
            p1_moe: false,
        })
        .and_then(|mut g| {
            // PW-04 (default off): ASTRAL_SHARED_ROWS=B or B:min_n, see Gemv::set_shared_rows.
            if let Some(v) = std::env::var_os("ASTRAL_SHARED_ROWS") {
                let v = v.to_string_lossy().into_owned();
                let (b, n) = v.split_once(':').unwrap_or((v.as_str(), "0"));
                match (b.parse::<u32>(), n.parse::<u32>()) {
                    (Ok(b), Ok(n)) => g.set_shared_rows(b, n)?,
                    _ => return Err(invalid(format!("ASTRAL_SHARED_ROWS={v}: want B or B:min_n"))),
                }
            }
            // M4-C (default tf32; f16 is lossy): ASTRAL_Q4_DENSE_MMA=f16 runs the Q8_0 matrices of launch_tf32 on f16 mma.
            match std::env::var_os("ASTRAL_Q4_DENSE_MMA") {
                None => {}
                Some(v) if v == "tf32" => g.q8_f16 = false,
                Some(v) if v == "f16" => g.q8_f16 = true,
                Some(v) => return Err(invalid(format!("ASTRAL_Q4_DENSE_MMA={}: want tf32 or f16", v.to_string_lossy()))),
            }
            // Q4-21 (default off): ASTRAL_Q4_GEMM_L=1 runs f16 Q8_0 launches of at least 256 rows in 128 x 128 tiles (the same bits).
            match std::env::var_os("ASTRAL_Q4_GEMM_L") {
                None => {}
                Some(v) if v == "1" => g.q8_l = true,
                Some(v) if v == "0" => g.q8_l = false,
                Some(v) => return Err(invalid(format!("ASTRAL_Q4_GEMM_L={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-21 (default off, P1): ASTRAL_Q4_BF16_L=1 runs BF16 launch_tf32 launches of more than 16 rows on f16 mma.
            match std::env::var_os("ASTRAL_Q4_BF16_L") {
                None => {}
                Some(v) if v == "1" => g.bf16_l = true,
                Some(v) if v == "0" => g.bf16_l = false,
                Some(v) => return Err(invalid(format!("ASTRAL_Q4_BF16_L={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-21 (default off, P1): ASTRAL_Q4_DENSE_S8=1 runs large Q8_0 launch_tf32 launches on int8 mma (P0's bits).
            match std::env::var_os("ASTRAL_Q4_DENSE_S8") {
                None => {}
                Some(v) if v == "1" => g.dense_s8 = true,
                Some(v) if v == "0" => g.dense_s8 = false,
                Some(v) => return Err(invalid(format!("ASTRAL_Q4_DENSE_S8={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-21 (default 1): ASTRAL_Q4_S8_KS=2 or 4 gives the int8 dense GEMM 2 or 4 Q8_0 blocks per pipeline stage.
            if let Some(v) = std::env::var_os("ASTRAL_Q4_S8_KS") {
                match v.to_str() {
                    Some("1") => g.set_s8_ks(1)?,
                    Some("2") => g.set_s8_ks(2)?,
                    Some("4") => g.set_s8_ks(4)?,
                    _ => return Err(invalid(format!("ASTRAL_Q4_S8_KS={}: want 1, 2 or 4", v.to_string_lossy()))),
                }
            }
            // Q4-21 (default 4): ASTRAL_Q4_S8_G=2 makes the b128 int8 dense GEMM scale every 2 blocks instead of 4.
            g.set_s8_g(match std::env::var_os("ASTRAL_Q4_S8_G") {
                None => 4,
                Some(v) if v == "2" => 2,
                Some(v) if v == "4" => 4,
                Some(v) => return Err(invalid(format!("ASTRAL_Q4_S8_G={}: want 2 or 4", v.to_string_lossy()))),
            })?;
            // Q4-14b (default on): ASTRAL_MOE_GROUP=0 turns off the grouped routed NVFP4 kernel.
            match std::env::var_os("ASTRAL_MOE_GROUP") {
                None => {}
                Some(v) if v == "1" => g.moe_group = true,
                Some(v) if v == "0" => g.moe_group = false,
                Some(v) => return Err(invalid(format!("ASTRAL_MOE_GROUP={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-14c (default on): ASTRAL_MOE_SORT=0 turns off the sorted routed NVFP4 kernel for long launches.
            match std::env::var_os("ASTRAL_MOE_SORT") {
                None => {}
                Some(v) if v == "1" => g.moe_sort = true,
                Some(v) if v == "0" => g.moe_sort = false,
                Some(v) => return Err(invalid(format!("ASTRAL_MOE_SORT={}: want 0 or 1", v.to_string_lossy()))),
            }
            // Q4-14d (default off): ASTRAL_P1_PREFILL=dense|moe|all turns on the P1 prefill paths, 0 keeps them off.
            match std::env::var_os("ASTRAL_P1_PREFILL") {
                None => {}
                Some(v) if v == "0" => g.set_p1_prefill(false, false),
                Some(v) if v == "dense" => g.set_p1_prefill(true, false),
                Some(v) if v == "moe" => g.set_p1_prefill(false, true),
                Some(v) if v == "all" => g.set_p1_prefill(true, true),
                Some(v) => return Err(invalid(format!("ASTRAL_P1_PREFILL={}: want 0, dense, moe or all", v.to_string_lossy()))),
            }
            Ok(g)
        })
    }

    /// PW-04: with `rows` 2, 4 or 8, a BF16 launch whose slots all read one matrix (`n_mats == 1`, more than one
    /// slot, `n >= min_n`, on the warp-per-row path) takes the shared-matrix kernel: each weight row is read once
    /// for up to `rows` slots. Every slot's output bits are those of the warp-per-row kernel, so only the time
    /// changes. 1 turns it off (the default).
    pub fn set_shared_rows(&mut self, rows: u32, min_n: u32) -> Result<()> {
        if ![1, 2, 4, 8].contains(&rows) {
            return Err(invalid(format!("shared rows {rows}: want 1, 2, 4 or 8")));
        }
        (self.shared_rows, self.shared_min_n) = (rows, min_n);
        Ok(())
    }

    /// The [`Gemv::set_shared_rows`] setting, `(rows, min_n)`.
    pub fn shared_rows(&self) -> (u32, u32) {
        (self.shared_rows, self.shared_min_n)
    }

    /// Q4-14b: with `on` (the default; `ASTRAL_MOE_GROUP=0` turns it off) [`Gemv::launch_ids_grouped`] shares each
    /// expert's weight loads between the slots that chose it. Only the time changes.
    pub fn set_moe_group(&mut self, on: bool) {
        self.moe_group = on;
    }

    /// L1 (v3.0.421): with `on` [`Gemv::launch_ids`] (1 to 64 slots) and [`Gemv::launch_ids_grouped`] run the IQ types on
    /// `astral_gemv_<iq>_mrx*` (`ASTRAL_Q4_IQ_MRX=1`): the same bits, 2 rows a warp up to 16 slots and 4 above.
    pub fn set_iq_mrx(&mut self, on: bool) {
        self.iq_mrx = on;
    }

    /// L1 (v3.0.425, B class): with `on` [`Gemv::iq_dq`] admits IQ3_XXS / IQ3_S matrices (`ASTRAL_Q4_IQ_DQ=1`).
    pub fn set_iq_dq(&mut self, on: bool) {
        self.iq_dq = on;
    }

    /// L4 (v3.0.436, A class): with `on` [`Gemv::launch_ids_dq`] takes `astral_gemv_iq3_s_dq3{a,b,c}` for IQ3_S where the shape
    /// allows (`ASTRAL_Q4_IQ_DQ3=1`); the outputs keep the bits of `astral_gemv_iq3_s_dq`.
    pub fn set_iq_dq3(&mut self, on: bool) {
        self.iq_dq3 = on;
    }

    /// L4 (v3.0.441, A class): [`Gemv::set_iq_dq3`] for IQ3_XXS (`astral_gemv_iq3_xxs_dq3{a,b,c}`, `ASTRAL_Q4_IQ_DQ3X=1`).
    pub fn set_iq_dq3x(&mut self, on: bool) {
        self.iq_dq3x = on;
    }

    /// Whether [`Gemv::launch_ids_dq`] takes `m` (an IQ3_XXS / IQ3_S matrix) under [`Gemv::set_iq_dq`].
    pub fn iq_dq(&self, m: &GemvMatrix) -> bool {
        self.iq_dq && matches!(m.ty, GemvType::Iq3Xxs | GemvType::Iq3S)
    }

    /// The [`Gemv::set_moe_group`] setting.
    pub fn moe_group(&self) -> bool {
        self.moe_group
    }

    /// Q4-14c: with `on` (the default; `ASTRAL_MOE_SORT=0` turns it off) the caller routes long launches through
    /// [`Gemv::sort_slots`] and [`Gemv::launch_sorted`]. Only the time changes.
    pub fn set_moe_sort(&mut self, on: bool) {
        self.moe_sort = on;
    }

    /// The [`Gemv::set_moe_sort`] setting.
    pub fn moe_sort(&self) -> bool {
        self.moe_sort
    }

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
    /// L4 (`ASTRAL_Q4_PF_BF16S` / `ASTRAL_Q4_PF_F16S`): `x` 16-bit streams when it holds u16 (`_mwb` / `_mwrb` where `_mw` / `_mwr` would
    /// run, else `_mnb`; the `h` forms for f16).
    pub fn launch_bf16_norm<T: DeviceCopy>(&self, stream: &Stream, m: &GemvMatrix, x: &impl Dev<T>, inv: &impl Dev<f32>, w: &impl Dev<f32>, y: &mut impl DevMut<f32>, rows: u32) -> Result<()> {
        let xb = bf16_streams::<T>("gemm bf16 norm")?;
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
        // and, x 16-bit, _mnb / _mwb / _mwrb / _mnh / _mwh / _mwrh (the same element counts, 8-byte reads at multiples of 4 values); plane validated
        // at upload, x / y by `check` (x stride k), inv holds k / 2048 values per row and the weight's length divides k and is a
        // multiple of 4 (every 16-byte read in bounds and aligned).
        unsafe {
            match (wide, xb) {
                (Some(_), true) => self.bf16_mwb_fn[usize::from(self.stream_f16)][usize::from(self.bf16_mw == 2)].launch(cfg, stream, &mut params),
                (None, true) => self.bf16_mnb_fn[usize::from(self.stream_f16)].launch(cfg, stream, &mut params),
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
        self.iq_t128 = on;
    }

    /// Q4-21 (`ASTRAL_Q4_IQ_T256`): with IQ_T128, IQ_RAW and IQ_W8 the IQ int8 kernels take items of up to 256 tokens.
    pub fn set_iq_t256(&mut self, on: bool) {
        self.iq_t256 = on;
    }

    /// Whether the 8-warp raw-block IQ int8 kernels run in their 256-token, 16-warp form.
    fn iq_t256w(&self) -> bool {
        self.iq_t256 && self.iq_t128 && self.iq_raw && self.iq_w8
    }

    /// Q4-21: pipeline stages of s8_lw (with `set_s8_lw(1)`): 3 = `astral_gemm_q8_0_s8_lws3`, 4 = `_lws4`, anything else: off.
    pub fn set_s8_lws(&mut self, v: u8) {
        self.s8_lws = if matches!(v, 3 | 4) { v } else { 0 };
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
        self.iq_lb = on;
    }

    pub fn set_iq_raw(&mut self, on: bool) {
        self.iq_raw = on;
    }

    /// Q4-21: the work-item size [`Gemv::launch_mma`] expects for `m` (its items from [`Gemv::moe_mma_items_tok`]): 128 when
    /// `m` takes the IQ int8 kernel and ASTRAL_Q4_IQ_T128 is on, else [`MMA_TOKENS`]. Activations must carry an f16 copy.
    pub fn iq_s8_tok(&self, m: &GemvMatrix) -> u32 {
        match self.iq_s8_index(m) {
            Some(_) if self.iq_t256w() => 256,
            Some(_) if self.iq_t128 => 128,
            _ => MMA_TOKENS as u32,
        }
    }

    fn iq_s8_index(&self, m: &GemvMatrix) -> Option<usize> {
        let si = match m.ty {
            GemvType::Iq2Xxs => 0,
            GemvType::Iq3Xxs => 1,
            GemvType::Iq3S => 2,
            // Raw-block kernels only (t128r / t128w / t128s).
            GemvType::Iq2Xs if self.iq_lb && self.iq_t128 && self.iq_raw => 3,
            GemvType::Iq2S if self.iq_lb && self.iq_t128 && self.iq_raw => 4,
            GemvType::Iq1M if self.iq_lb && self.iq_t128 && self.iq_raw => 5,
            _ => return None,
        };
        (self.iq_s8 && m.k.is_multiple_of(256) && m.n.is_multiple_of(64)).then_some(si)
    }

    pub fn set_iq_s8(&mut self, on: bool) {
        self.iq_s8 = on;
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
                    if m.b128 && m.k.is_multiple_of(128) {
                        self.quantize_b128(stream, x, x_stride, rows, qa)?;
                    } else {
                        self.quantize(stream, x, x_stride, rows, qa)?;
                    }
                    self.s8_fills.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return self.launch_q8_s8_l(stream, m, qa, rows, y);
                }
            }
            let large = self.q8_f16 && self.q8_l && rows >= 256;
            if m.q6 && self.q8_f16 && !large {
                let f = &self.f16q6[if big { 0 } else { 1 }];
                let mut params = [param(&mut pq), param(&mut pa), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut t), param(&mut psc)];
                // SAFETY: params match GEMM_Q6_F16_ENTRY in gemv.cu (GEMM_Q8_F16_ENTRY's list); upload_q6 sized the packed rows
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
            // SAFETY: params match the GEMM_Q8_TF32_ENTRY and GEMM_Q8_F16_ENTRY kernels in gemv.cu (the same signature); the value plane (k bytes per row) and the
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
        // Warps per block: 8, or under ASTRAL_Q4_Q6MMA_WIDE 32 below 128 row blocks and 16 below 512 (at most one per Q8_0 block).
        let blocks = m.n.div_ceil(16);
        let w = if !self.q6_mma_wide || blocks >= 512 || m.k < 512 {
            8
        } else if blocks >= 128 || m.k < 1024 {
            16
        } else {
            32
        };
        // L4 (v3.0.478, ASTRAL_Q4_Q6MMA_PIPE=1): the 8-warp form's bits, rows and x staged Q6P_STAGES chunks deep.
        let pipe = w == 8 && self.q6_mma_pipe_fits(m, x, x_stride);
        let f = match w {
            _ if pipe => &self.q6_mma_p,
            8 if self.mma_stage && m.k.is_multiple_of(256) => &self.q6_mma_st,
            8 => &self.q6_mma,
            16 => &self.q6_mma_w[0],
            _ => &self.q6_mma_w[1],
        };
        let smem = if pipe { Q6P_STAGES * (16 * 208 + 1056 * rows) + 8 * 16 * 8 * 4 } else { 0 };
        let cfg = LaunchConfig { grid: (blocks, 1, 1), block: (32 * w, 1, 1), shared_mem_bytes: smem };
        let mut params = [param(&mut pq), param(&mut pa), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut t), param(&mut psc)];
        // SAFETY: params match astral_gemv_q6_mma{,16,32,_st,_p} in gemv.cu; upload_q6 sized the packed rows (n of 3 k / 4 bytes:
        // nibble words then 16-bit high pairs, every 8-byte load aligned since k % 32 == 0; _st's and _p's 16-byte copies aligned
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
        // L4 (ASTRAL_Q4_MMA_STAGE=1): the staged form, the same sums (two 16 x 1056-byte stages of dynamic shared memory).
        let (f, smem) = if self.mma_stage { (&self.bf16_mma_st, 2 * 16 * 1056) } else { (&self.bf16_mma, 0) };
        let cfg = LaunchConfig { grid: (m.n.div_ceil(16), 1, 1), block: (1024, 1, 1), shared_mem_bytes: smem };
        let mut params = [param(&mut pq), param(&mut px), param(&mut py), param(&mut n), param(&mut k), param(&mut xs), param(&mut t), param(&mut psc)];
        // SAFETY: params match astral_gemv_bf16_mma and _st in gemv.cu; the plane holds n rows of k bf16 (8-byte reads at multiples
        // of 4 values, 16-byte copies at multiples of 8, k % 512 == 0), rows past n read the last row and are not written; x / y
        // were checked by `check` (x 16-byte aligned, stride a multiple of 4, rows <= 8); _st's stages fit its dynamic shared memory.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// L4 (v3.0.443, `ASTRAL_Q4_Q6MMA_WIDE`): 16 / 32 warps per block in [`Gemv::launch_q6_mma`] for matrices of few row blocks
    /// (other sums than the 8-warp form; a row's outputs still independent of the launch width).
    pub fn set_q6_mma_wide(&mut self, on: bool) {
        self.q6_mma_wide = on;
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

    /// L4 (v3.0.446, `ASTRAL_Q4_MMA_STAGE`): the staged forms of [`Gemv::launch_q6_mma`] (8 warps, k % 256 == 0) and
    /// [`Gemv::launch_bf16_mma`] (the same bits).
    pub fn set_mma_stage(&mut self, on: bool) {
        self.mma_stage = on;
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
            && !(m.b128 && m.k.is_multiple_of(128))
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

    /// Q4-21: blocks per int32 sum of the b128 int8 dense GEMM (2 or 4; see `ASTRAL_Q4_S8_G`).
    pub fn set_s8_g(&mut self, kg: u32) -> Result<()> {
        if kg != 2 && kg != 4 {
            return Err(invalid(format!("s8 g {kg}: want 2 or 4")));
        }
        self.s8_g_fn[(kg / 2 - 1) as usize].set_max_dynamic_shared(s8_g_smem(kg))?;
        self.s8_g = kg;
        Ok(())
    }

    /// Q4-21: [`Gemv::quantize`] with one scale per 128 values (`astral_quantize_x_q8_b128`; `out.k % 128 == 0`), stored in all
    /// four per-32 slots, for b128 matrices.
    pub fn quantize_b128(&self, stream: &Stream, x: &impl Dev<f32>, x_stride: u32, slots: u32, out: &mut QAct) -> Result<()> {
        if slots == 0 || slots > out.max_slots || !out.k.is_multiple_of(128) || !x_stride.is_multiple_of(4) || x.dptr() % 16 != 0 {
            return Err(invalid(format!("quantize b128: {slots} slots (buffer {}), k {}, x stride {x_stride}", out.max_slots, out.k)));
        }
        let need = (slots as usize - 1) * x_stride as usize + out.k as usize;
        if x.dlen() < need {
            return Err(invalid(format!("quantize b128: x has {} values, need {need}", x.dlen())));
        }
        let total = slots * out.k / 128;
        let (mut pq, mut pd, mut ph) = out.planes_for(slots)?;
        let (mut px, mut k, mut xs, mut tb) = (x.dptr(), out.k, x_stride, total);
        let mut p = [param(&mut px), param(&mut pq), param(&mut pd), param(&mut ph), param(&mut k), param(&mut xs), param(&mut tb)];
        let cfg = LaunchConfig { grid: (total.div_ceil(8), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_quantize_x_q8_b128; x (16-byte aligned, stride % 4 == 0) and the output planes were
        // size-checked, k % 128 == 0.
        unsafe { self.quant_b128.launch(cfg, stream, &mut p) }
    }

    /// Q4-21 diagnostic: `blocks` blocks of 8 warps, each running 8 chains of `iters` mma.sync of `mode` (0 s8 m16n8k32, 1 f16
    /// m16n8k16 f32 sums, 2 f16 sums, 3 e4m3 m16n8k32 f32 sums); `out` holds `blocks` x 256 floats.
    pub fn bench_mma(&self, stream: &Stream, mode: u32, iters: u32, blocks: u32, out: &mut impl DevMut<f32>) -> Result<()> {
        if mode > 3 || out.dlen() < blocks as usize * 256 {
            return Err(invalid(format!("bench mma: mode {mode}, out {} for {blocks} blocks", out.dlen())));
        }
        let (mut md, mut it, mut po) = (mode, iters, out.dptr());
        let mut p = [param(&mut md), param(&mut it), param(&mut po)];
        let cfg = LaunchConfig { grid: (blocks, 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_bench_mma; out holds one float per thread.
        unsafe { self.bench_mma_fn.launch(cfg, stream, &mut p) }
    }

    /// Q4-21: Q8_0 blocks per pipeline stage of the int8 dense GEMM (1, 2 or 4; see `ASTRAL_Q4_S8_KS`).
    pub fn set_s8_ks(&mut self, ks: u32) -> Result<()> {
        match ks {
            1 => {}
            2 | 4 => self.s8_k_fn[(ks / 2 - 1) as usize].set_max_dynamic_shared(s8_ks_smem(ks))?,
            _ => return Err(invalid(format!("s8 ks {ks}: want 1, 2 or 4"))),
        }
        self.s8_ks = ks;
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
    /// quantised by [`Gemv::quantize`] (`x.k == m.k`); the outputs are bit for bit [`Gemv::launch_items`]'s. A b128 matrix
    /// ([`GemvMatrix::b128`]) takes `astral_gemm_q8_0_s8_g{2,4}` instead (activations from [`Gemv::quantize_b128`]; P1).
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
        let ks = self.s8_ks;
        let lwn = m.k.is_multiple_of(256) && (self.s8_lw == 6 || (self.s8_lw == 5 && m.n >= 2048));
        let (f, smem) = if m.b128 && m.k.is_multiple_of(128) {
            (&self.s8_g_fn[(self.s8_g / 2 - 1) as usize], s8_g_smem(self.s8_g))
        } else if ks > 1 && (m.k / 32).is_multiple_of(ks) {
            (&self.s8_k_fn[(ks / 2 - 1) as usize], s8_ks_smem(ks))
        } else if self.s8_lw == 1 && self.s8_lws >= 3 && m.k.is_multiple_of(256) {
            (&self.s8_lws_fn[usize::from(self.s8_lws - 3)], u32::from(self.s8_lws) * S8WS_STAGE)
        } else if self.s8_lw == 4 && m.k.is_multiple_of(256) {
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
        let bn = if lwn && !(m.b128 && m.k.is_multiple_of(128)) && !(ks > 1 && (m.k / 32).is_multiple_of(ks)) { 256 } else { 128 };
        let cfg = LaunchConfig { grid: (m.n.div_ceil(bn), rows.div_ceil(128), 1), block: (256, 1, 1), shared_mem_bytes: smem };
        let mut params = [param(&mut pq), param(&mut pa), param(&mut px), param(&mut pxd), param(&mut py), param(&mut n), param(&mut k), param(&mut t), param(&mut psc)];
        // SAFETY: params match astral_gemm_q8_0_s8_l (and _lwn, 256-row tiles on a grid of n / 256); the planes were validated at upload (k bytes and k / 32 f16 scales per row), the
        // activations hold `rows` quantised vectors of k (int8 and k / 32 scales) and y rows x n; k % 32 == 0 keeps every 16-byte
        // cp.async inside a row, and rows past `rows` or n read clamped rows and are not stored.
        unsafe { f.launch(cfg, stream, &mut params) }
    }

    /// Q4-21 (P1): the gated-residual mix of `rows` tokens in one launch: `out[t][h] = sum over k of sigm((up a[t])[k H + h])
    /// n[t][k][h] / 4` (`up`: `4 h` BF16 rows of `k`; `a`: `[rows][k]`; `n`: `[rows][4][h]`), f16 mma with f32 sums.
    pub fn set_hc_mix2(&mut self, on: bool) {
        self.hc_mix2 = on;
    }

    /// Q4-21 (`ASTRAL_Q4_HC_MIX64`): the MIX_Q mix in 64-row blocks (the same bits).
    pub fn set_hc_mix64(&mut self, on: bool) {
        self.hc_mix64 = on;
    }

    /// L4: whether u16 residual streams hold f16 (`ASTRAL_Q4_PF_F16S=1`) rather than BF16 values.
    pub fn set_stream_f16(&mut self, on: bool) {
        self.stream_f16 = on;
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
    fn hc_mix_mma_q<T: DeviceCopy>(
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
        // L4: 16-bit streams only on the lazy (normalised as read) forms.
        if bf16_streams::<T>("hc_mix_mma_q")? {
            if norm.is_none() {
                return Err(invalid("hc_mix_mma_q: 16-bit streams without their 1 / rms".into()));
            }
            let sf = usize::from(self.stream_f16);
            let f = if self.hc_mix64 { &self.hc_mix_mma64nqb[sf] } else { &self.hc_mix_mma_nqb[sf][usize::from(self.hc_mix2)] };
            // SAFETY: as below; _mma_nqb / _mma2nqb / _mma64nqb (and the _nqh forms) take the same params with x 16-bit (the same element counts, 4-byte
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
        let xb = bf16_streams::<T>("hc_mix_mma")?;
        if xb && norm.is_none() {
            return Err(invalid("hc_mix_mma: 16-bit streams without their 1 / rms".into()));
        }
        if let Some((mut pi, mut pw, mut wp)) = norm {
            let mut params = [param(&mut pu), param(&mut pa), param(&mut pn), param(&mut po), param(&mut h_), param(&mut k_), param(&mut t), param(&mut pi), param(&mut pw), param(&mut wp)];
            let f = if xb { &self.hc_mix_mma_nb[usize::from(self.stream_f16)][mix2] } else { &self.hc_mix_mma_n[mix2] };
            // SAFETY: params match astral_q4_hc_mix_mma_n / _mma2n (and _nb / _2nb / _nh / _2nh, x 16-bit: the same element counts, 4-byte reads at even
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
        let (mut px, mut k, mut xs, mut tb) = (x.dptr(), out.k, x_stride, total);
        let mut p = [param(&mut px), param(&mut pq), param(&mut pd), param(&mut ph), param(&mut k), param(&mut xs), param(&mut tb)];
        let cfg = LaunchConfig { grid: (total.div_ceil(8), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_quantize_x_q8; x and the output planes (f16 included, when
        // allocated: max_slots rows of k) were size-checked.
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

    /// L4 (`ASTRAL_Q4_PF_Y16=1`): [`Gemv::launch_mma`] of an IQ matrix on the t128w kernel (IQ_S8 + IQ_T128 + IQ_RAW + IQ_W8, not
    /// IQ_T256) with y stored in f16 (`astral_gemm_*_s8_t128wh`: each value the f32 kernel's, rounded to nearest even and saturated at
    /// +-65504). Only without split-K (at least 256 blocks); returns false, launching nothing, where that kernel would not run.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mma_y16(
        &self,
        stream: &Stream,
        m: &GemvMatrix,
        x: &QAct,
        x_rows: u32,
        y: &mut dyn DevMut<u16>,
        y_rows: u32,
        items: &DeviceBuffer<u32>,
        n_items: u32,
        xidx: &DeviceBuffer<u32>,
        yidx: &DeviceBuffer<u32>,
        idx_len: u32,
    ) -> Result<bool> {
        let Some(si) = self.iq_s8_index(m) else { return Ok(false) };
        let blocks = (m.n / 64) * n_items;
        let one_split = blocks >= 256 || std::env::var_os("ASTRAL_NO_SPLITK").is_some();
        if !(self.iq_t128 && self.iq_raw && self.iq_w8) || self.iq_t256w() || !one_split || x.h.is_none() || !m.n.is_multiple_of(64) {
            return Ok(false);
        }
        if n_items == 0 || x_rows == 0 || y_rows == 0 || idx_len == 0 || m.k != x.k || x_rows > x.max_slots || !m.k.is_multiple_of(256) {
            return Err(invalid(format!("launch_mma_y16: {n_items} items, {x_rows} rows, n {} k {} (activations k {})", m.n, m.k, x.k)));
        }
        if items.len() < 3 * n_items as usize || xidx.len() < idx_len as usize || yidx.len() < idx_len as usize || y.dlen() < y_rows as usize * m.n as usize {
            return Err(invalid("launch_mma_y16: work lists or y too small".into()));
        }
        let (rq, _) = m.ty.row_bytes(m.k);
        let (mut pq, mut px, mut pd, mut py, mut n, mut k) = (m.qs.device_ptr(), x.q.device_ptr(), x.d.device_ptr(), y.dptr(), m.n, m.k);
        let mut mq = (rq * m.n as usize) as u64;
        let (mut pi, mut pxi, mut pyi, mut il, mut xr, mut yr) = (items.device_ptr(), xidx.device_ptr(), yidx.device_ptr(), idx_len, x_rows, y_rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let (mut nm, mut ktps, mut partial) = (m.n_mats, m.k / 64, 0u32);
        let mut params = [
            param(&mut pq),
            param(&mut px),
            param(&mut pd),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut pi),
            param(&mut pxi),
            param(&mut pyi),
            param(&mut il),
            param(&mut xr),
            param(&mut yr),
            param(&mut psc),
            param(&mut nm),
            param(&mut ktps),
            param(&mut partial),
        ];
        let cfg = LaunchConfig { grid: (m.n / 64, n_items, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match GEMM_IQ_S8_ENTRY_WH (GEMM_IQ_S8_ENTRY_W's with y as f16); the IQ plane was validated at upload (k / 256
        // blocks per row, padded for the raw copies), the activations hold max_slots >= x_rows rows of k, the work lists cover n_items /
        // idx_len, y holds y_rows x n values, one split (kt_per_split = k / 64, no partial sums), and the kernel clamps every index.
        unsafe { self.iq_s8_t128wh_fn[si].launch(cfg, stream, &mut params) }?;
        Ok(true)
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
        let one_split = blocks >= 256 || std::env::var_os("ASTRAL_NO_SPLITK").is_some();
        if !(self.iq_t128 && self.iq_raw && self.iq_w8) || !one_split || x.h.is_none() || !m.n.is_multiple_of(64) || !units.is_multiple_of(32) || out.k != units {
            return Ok(false);
        }
        if n_items == 0 || x_rows == 0 || y_rows == 0 || idx_len == 0 || m.k != x.k || x_rows > x.max_slots || !m.k.is_multiple_of(256) {
            return Err(invalid(format!("launch_mma_swq: {n_items} items, {x_rows} rows, n {} k {} (activations k {})", m.n, m.k, x.k)));
        }
        if items.len() < 3 * n_items as usize || xidx.len() < idx_len as usize || yidx.len() < idx_len as usize {
            return Err(invalid("launch_mma_swq: work lists too small".into()));
        }
        let (rq, _) = m.ty.row_bytes(m.k);
        let (oq, od, oh) = out.planes_for(y_rows)?;
        let (mut pq, mut px, mut pd, mut n, mut k) = (m.qs.device_ptr(), x.q.device_ptr(), x.d.device_ptr(), m.n, m.k);
        let mut mq = (rq * m.n as usize) as u64;
        let (mut pi, mut pxi, mut pyi, mut il, mut xr, mut yr) = (items.device_ptr(), xidx.device_ptr(), yidx.device_ptr(), idx_len, x_rows, y_rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut nm = m.n_mats;
        let (mut pq8, mut pd8, mut ph8) = (oq, od, oh);
        let mut params = [
            param(&mut pq),
            param(&mut px),
            param(&mut pd),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut pi),
            param(&mut pxi),
            param(&mut pyi),
            param(&mut il),
            param(&mut xr),
            param(&mut yr),
            param(&mut psc),
            param(&mut nm),
            param(&mut pq8),
            param(&mut pd8),
            param(&mut ph8),
        ];
        let wide = self.iq_t256w();
        let cfg = match wide {
            true => LaunchConfig { grid: (m.n / 64, n_items, 1), block: (512, 1, 1), shared_mem_bytes: IQ_T256_SMEM },
            false => LaunchConfig { grid: (m.n / 64, n_items, 1), block: (256, 1, 1), shared_mem_bytes: 0 },
        };
        let f = if wide { &self.iq_s8_t256s_fn[si] } else { &self.iq_s8_t128s_fn[si] };
        // SAFETY: params match GEMM_IQ_S8_ENTRY_S (and _S16, items of up to 256 tokens from iq_s8_tok); the IQ plane was validated at upload (k / 256 blocks per row, padded for the raw
        // copies), the activations hold max_slots >= x_rows rows of k, the work lists cover n_items / idx_len, `out` holds y_rows
        // vectors of n / 2 (planes_for), and the kernel clamps every index; n % 64, (n / 2) % 32 and k % 256 checked.
        unsafe { f.launch(cfg, stream, &mut params) }?;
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
        if fi >= 2 && (x.h.is_none() || !m.n.is_multiple_of(64)) {
            return Err(invalid(format!("launch_mma: {:?} needs f16 activations and n % 64 == 0 (n {})", m.ty, m.n)));
        }
        if n_items == 0 || x_rows == 0 || y_rows == 0 || idx_len == 0 || m.k != x.k || x_rows > x.max_slots || !m.n.is_multiple_of(16) {
            return Err(invalid(format!("launch_mma: {n_items} items, {x_rows} rows, n {} k {} (activations k {})", m.n, m.k, x.k)));
        }
        if items.len() < 3 * n_items as usize || xidx.len() < idx_len as usize || yidx.len() < idx_len as usize || y.dlen() < y_rows as usize * m.n as usize {
            return Err(invalid("launch_mma: work lists or y too small".into()));
        }
        let (rq, ra) = m.ty.row_bytes(m.k);
        let (mut pq, mut pa, mut px, mut pd, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), x.q.device_ptr(), x.d.device_ptr(), y.dptr());
        let (mut n, mut k) = (m.n, m.k);
        let (mut mq, mut ma) = ((rq * m.n as usize) as u64, (ra * m.n as usize) as u64);
        let (mut pi, mut pxi, mut pyi, mut il, mut xr, mut yr) = (items.device_ptr(), xidx.device_ptr(), yidx.device_ptr(), idx_len, x_rows, y_rows);
        // f16 path (dequantised weights, f16 activations) when the activations carry an f16 copy.
        if let Some(h) = x.h.as_ref().filter(|_| fi >= 2 || (m.n.is_multiple_of(64) && m.k.is_multiple_of(64) && std::env::var_os("ASTRAL_MMA_INT8").is_none())) {
            let mut ph = h.device_ptr();
            let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
            let mut nm = m.n_mats;
            // Split K when the grid would be too small to fill the GPU (dense layers, short
            // prompts); partial sums are added atomically into a zeroed y.
            let kt = m.k / 64;
            let blocks = (m.n / 64) * n_items;
            let mut splits = if blocks >= 256 || std::env::var_os("ASTRAL_NO_SPLITK").is_some() { 1 } else { 256u32.div_ceil(blocks).min(kt).min(8) };
            let y_len = y_rows as u64 * m.n as u64;
            if let Some(w) = self.split_ws.as_ref() {
                splits = splits.min((w.len() as u64 / y_len).clamp(1, 8) as u32);
            }
            let mut ktps = kt.div_ceil(splits);
            let splits = kt.div_ceil(ktps);
            // With a workspace the splits store partial sums there (deterministic); else they add
            // atomically into a zeroed y.
            let ws = self.split_ws.as_ref().filter(|_| splits > 1);
            let mut partial = ws.is_some() as u32;
            let mut py = ws.map_or(py, |w| w.device_ptr());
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
            if let Some(si) = self.iq_s8_index(m) {
                let w8 = self.iq_t128 && self.iq_raw && self.iq_w8;
                let wide = self.iq_t256w();
                if w8 {
                    cfg.block = (256, 1, 1);
                }
                if wide {
                    (cfg.block, cfg.shared_mem_bytes) = ((512, 1, 1), IQ_T256_SMEM);
                }
                let mut params = [
                    param(&mut pq),
                    param(&mut px),
                    param(&mut pd),
                    param(&mut py),
                    param(&mut n),
                    param(&mut k),
                    param(&mut mq),
                    param(&mut pi),
                    param(&mut pxi),
                    param(&mut pyi),
                    param(&mut il),
                    param(&mut xr),
                    param(&mut yr),
                    param(&mut psc),
                    param(&mut nm),
                    param(&mut ktps),
                    param(&mut partial),
                ];
                let f = match (self.iq_t128, self.iq_raw) {
                    _ if wide => &self.iq_s8_t256w_fn[si],
                    _ if w8 => &self.iq_s8_t128w_fn[si],
                    (true, true) => &self.iq_s8_t128r_fn[si],
                    (true, false) => &self.iq_s8_t128_fn[si],
                    _ => &self.iq_s8_fn[si],
                };
                // SAFETY: params match GEMM_IQ_S8_ENTRY; the IQ plane was validated at upload (k / 256 blocks per row), the int8 / scale planes hold max_slots >= x_rows rows of k, the work lists cover n_items /
                // idx_len, y (or the split workspace) covers y_rows x n per split, the kernel clamps every index (an item's count
                // to the kernel's token tile, which matches iq_s8_tok); n % 64 and k % 256 checked.
                unsafe { f.launch(cfg, stream, &mut params) }?;
            } else {
                let mut params = [
                    param(&mut pq),
                    param(&mut pa),
                    param(&mut ph),
                    param(&mut py),
                    param(&mut n),
                    param(&mut k),
                    param(&mut mq),
                    param(&mut ma),
                    param(&mut pi),
                    param(&mut pxi),
                    param(&mut pyi),
                    param(&mut il),
                    param(&mut xr),
                    param(&mut yr),
                    param(&mut psc),
                    param(&mut nm),
                    param(&mut ktps),
                    param(&mut partial),
                ];
                let f3 = if fi >= 2 { &self.mma_iq[fi - 2] } else { &self.mma3[fi] };
                // SAFETY: params match GEMM_MMA3_ENTRY (and GEMM_IQ_MMA_ENTRY, the same list) in gemv.cu; planes validated at upload, the
                // f16 plane holds max_slots >= x_rows rows of k, the work lists cover n_items /
                // idx_len, y covers y_rows, the kernel clamps every index; n, k % 64 checked above.
                unsafe { f3.launch(cfg, stream, &mut params) }?;
            }
            if let Some(w) = ws {
                let (mut pw, mut po, mut nn, mut ns) = (w.device_ptr(), y.dptr(), y_len, splits);
                let mut sp = [param(&mut pw), param(&mut po), param(&mut nn), param(&mut ns)];
                let sc = LaunchConfig { grid: ((y_len as u32).div_ceil(256).min(4096), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
                // SAFETY: matches astral_sum_splits_f32; the workspace holds splits * y_len floats
                // (splits capped by its length above) and y holds y_len (checked).
                unsafe { self.sum_splits.launch(sc, stream, &mut sp) }?;
            }
            return Ok(());
        }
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
            param(&mut pxi),
            param(&mut pyi),
            param(&mut il),
            param(&mut xr),
            param(&mut yr),
            param(&mut psc),
            param(&mut nm),
        ];
        // The pipelined kernel needs whole 64-row tiles and 64-wide K stages.
        let v2 = m.n.is_multiple_of(64) && m.k.is_multiple_of(64) && std::env::var_os("ASTRAL_MMA_V1").is_none();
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

    /// K22-N2: whether any of [`Gemv::launch_mma4`], [`Gemv::launch_mma4_situ`] (NVFP4) and [`Gemv::launch_q8_mma4`]
    /// (Q8_0) accumulate each 64-wide K stage in f16 (added to the f32 accumulator once per stage). Lossy; set from
    /// `ASTRAL_F16ACC` when the `Gemv` is made (`1` both families, `fp4` or `q8` one, K22-N2b), off by default.
    pub fn f16acc(&self) -> bool {
        self.f16acc || self.f16acc_q8 || self.f16acc_fp4_32
    }

    /// K22-N2: switches [`Gemv::f16acc`] (the self-test runs both forms on the same inputs).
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
            && std::env::var_os("ASTRAL_MMA_INT8").is_none()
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
        let Some(h) = x.h.as_ref() else { return Err(invalid("launch_q8_mma4: activations have no f16 copy".into())) };
        if m.ty != GemvType::Q8_0
            || m.q6
            || !m.plain_rows()
            || !m.n.is_multiple_of(128)
            || !m.k.is_multiple_of(64)
            || m.k != x.k
            || n_items == 0
            || x_rows == 0
            || y_rows == 0
            || idx_len == 0
            || x_rows > x.max_slots
        {
            return Err(invalid(format!("launch_q8_mma4: {:?} n {} k {} (activations k {})", m.ty, m.n, m.k, x.k)));
        }
        if items.len() < 3 * n_items as usize || xidx.len() < idx_len as usize || yidx.len() < idx_len as usize || y.dlen() < y_rows as usize * m.n as usize {
            return Err(invalid("launch_q8_mma4: work lists or y too small".into()));
        }
        let (rq, ra) = m.ty.row_bytes(m.k);
        let (mut pq, mut pa, mut ph, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), h.device_ptr(), y.dptr());
        let (mut n, mut k) = (m.n, m.k);
        let (mut mq, mut ma) = ((rq * m.n as usize) as u64, (ra * m.n as usize) as u64);
        let (mut pi, mut pxi, mut pyi, mut il, mut xr, mut yr) = (items.device_ptr(), xidx.device_ptr(), yidx.device_ptr(), idx_len, x_rows, y_rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut nm = m.n_mats;
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut ph),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut ma),
            param(&mut pi),
            param(&mut pxi),
            param(&mut pyi),
            param(&mut il),
            param(&mut xr),
            param(&mut yr),
            param(&mut psc),
            param(&mut nm),
        ];
        let cfg = LaunchConfig { grid: (m.n / 128, n_items, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        let f = if self.f16acc_q8 { &self.q8_mma4h } else { &self.q8_mma4 };
        // SAFETY: params match astral_gemm_q8_0_mma4 in gemv.cu; planes validated at upload (Q8_0 scale
        // rows of k / 16 bytes, 4-byte aligned since k % 64 == 0), the f16 plane holds max_slots >= x_rows
        // rows of k, the work lists cover n_items / idx_len, y covers y_rows, the kernel clamps every
        // index; n % 128 and k % 64 checked above. astral_gemm_q8_0_mma4h takes the same parameters.
        unsafe { f.launch(cfg, stream, &mut params) }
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
        let Some(h) = x.h.as_ref() else { return Err(invalid("launch_mma4: activations have no f16 copy".into())) };
        if m.ty != GemvType::Nvfp4
            || !m.plain_rows()
            || !m.n.is_multiple_of(128)
            || !m.k.is_multiple_of(64)
            || m.k != x.k
            || n_items == 0
            || x_rows == 0
            || y_rows == 0
            || idx_len == 0
            || x_rows > x.max_slots
        {
            return Err(invalid(format!("launch_mma4: {:?} n {} k {} (activations k {})", m.ty, m.n, m.k, x.k)));
        }
        if items.len() < 3 * n_items as usize || xidx.len() < idx_len as usize || yidx.len() < idx_len as usize || y.dlen() < y_rows as usize * m.n as usize {
            return Err(invalid("launch_mma4: work lists or y too small".into()));
        }
        let (rq, ra) = m.ty.row_bytes(m.k);
        let (mut pq, mut pa, mut ph, mut py) = (m.qs.device_ptr(), m.aux.device_ptr(), h.device_ptr(), y.dptr());
        let (mut n, mut k) = (m.n, m.k);
        let (mut mq, mut ma) = ((rq * m.n as usize) as u64, (ra * m.n as usize) as u64);
        let (mut pi, mut pxi, mut pyi, mut il, mut xr, mut yr) = (items.device_ptr(), xidx.device_ptr(), yidx.device_ptr(), idx_len, x_rows, y_rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut nm = m.n_mats;
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut ph),
            param(&mut py),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut ma),
            param(&mut pi),
            param(&mut pxi),
            param(&mut pyi),
            param(&mut il),
            param(&mut xr),
            param(&mut yr),
            param(&mut psc),
            param(&mut nm),
        ];
        let cfg = LaunchConfig { grid: (m.n / 128, n_items, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        let f = if self.f16acc_fp4_32 {
            &self.mma4h32
        } else if self.f16acc {
            &self.mma4h
        } else {
            &self.mma4
        };
        // SAFETY: params match GEMM_MMA4_ENTRY in gemv.cu; planes validated at upload, the f16
        // plane holds max_slots >= x_rows rows of k, the work lists cover n_items / idx_len, y
        // covers y_rows, the kernel clamps every index; n % 128 and k % 64 checked above. The f16acc
        // form is the same macro instance with H = true.
        unsafe { f.launch(cfg, stream, &mut params) }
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
        if m.ty != GemvType::Nvfp4
            || !m.plain_rows()
            || m.n != 2 * n_ff
            || !n_ff.is_multiple_of(64)
            || !m.k.is_multiple_of(64)
            || m.k != x.k
            || out.h.is_none()
            || n_items == 0
            || x_rows == 0
            || y_rows == 0
            || idx_len == 0
            || x_rows > x.max_slots
        {
            return Err(invalid(format!("launch_mma4_situ: {:?} n {} k {} (activations k {}, out k {})", m.ty, m.n, m.k, x.k, n_ff)));
        }
        if items.len() < 3 * n_items as usize || xidx.len() < idx_len as usize || yidx.len() < idx_len as usize {
            return Err(invalid("launch_mma4_situ: work lists too small".into()));
        }
        let (mut oq, mut od, mut oh) = out.planes_for(y_rows)?;
        let (rq, ra) = m.ty.row_bytes(m.k);
        let (mut pq, mut pa, mut ph) = (m.qs.device_ptr(), m.aux.device_ptr(), h.device_ptr());
        let (mut n, mut k) = (n_ff, m.k);
        let (mut mq, mut ma) = ((rq * m.n as usize) as u64, (ra * m.n as usize) as u64);
        let (mut pi, mut pxi, mut pyi, mut il, mut xr, mut yr) = (items.device_ptr(), xidx.device_ptr(), yidx.device_ptr(), idx_len, x_rows, y_rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let (mut nm, mut be, mut l) = (m.n_mats, beta, lb);
        let mut params = [
            param(&mut pq),
            param(&mut pa),
            param(&mut ph),
            param(&mut oq),
            param(&mut od),
            param(&mut oh),
            param(&mut n),
            param(&mut k),
            param(&mut mq),
            param(&mut ma),
            param(&mut pi),
            param(&mut pxi),
            param(&mut pyi),
            param(&mut il),
            param(&mut xr),
            param(&mut yr),
            param(&mut psc),
            param(&mut nm),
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
        if !m.n.is_multiple_of(128) || !m.k.is_multiple_of(64) || m.k != x.k || n_items == 0 || x_rows == 0 || y_rows == 0 || idx_len == 0 || x_rows > x.max_slots {
            return Err(invalid(format!("launch_mma5: n {} k {} (activations k {})", m.n, m.k, x.k)));
        }
        let plane = m.n_mats as usize * m.n as usize * m.k as usize;
        if fq.len() < plane / 2
            || fs.len() < plane / 16
            || items.len() < 3 * n_items as usize
            || xidx.len() < idx_len as usize
            || yidx.len() < idx_len as usize
            || y.dlen() < y_rows as usize * m.n as usize
        {
            return Err(invalid("launch_mma5: planes, work lists or y too small".into()));
        }
        let (mut pq, mut pa, mut ph, mut py) = (fq.device_ptr(), fs.device_ptr(), h.device_ptr(), y.dptr());
        let (mut n, mut k) = (m.n, m.k);
        let (mut pi, mut pxi, mut pyi, mut il, mut xr, mut yr) = (items.device_ptr(), xidx.device_ptr(), yidx.device_ptr(), idx_len, x_rows, y_rows);
        let mut psc = m.mat_scale.as_ref().map_or(0, |b| b.device_ptr());
        let mut nm = m.n_mats;
        // Split K when the grid is too small to fill the GPU (about 2 blocks per SM resident).
        let kc = m.k / 64;
        let blocks = (m.n / 128) * n_items;
        let splits = if blocks >= 384 || std::env::var_os("ASTRAL_NO_SPLITK").is_some() { 1 } else { 512u32.div_ceil(blocks).min(kc).min(8) };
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
            param(&mut pi),
            param(&mut pxi),
            param(&mut pyi),
            param(&mut il),
            param(&mut xr),
            param(&mut yr),
            param(&mut psc),
            param(&mut nm),
            param(&mut kcps),
        ];
        // SAFETY: params match astral_gemm_nvfp4_mma5; the fragment planes hold n_mats * n * k
        // values (checked), the f16 activations max_slots >= x_rows rows of k, the work lists
        // cover n_items / idx_len, y covers y_rows; the kernel clamps every index.
        // v6 (32 x 64 warp tiles, `ASTRAL_MMA6=1`) measured slower than v5 on Qwen3.8 prefill.
        // Hopper (sm_90a build on an sm_90 device): the warpgroup-MMA kernel; else v5.
        let hopper = astral_kernels_src_has_sm90a() && stream.context().device().compute_capability().map(|(m, _)| m == 9).unwrap_or(false);
        let (f, smem) = if hopper && std::env::var_os("ASTRAL_NO_WGMMA").is_none() {
            if std::env::var_os("ASTRAL_WGMMA1").is_some() {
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
        let mx = m.mx_scale.as_ref().filter(|_| std::env::var_os("ASTRAL_MX_VIA_NVFP4").is_none());
        let (aux_ptr, ra) = match mx {
            Some(e) => (e.device_ptr(), m.k as usize / 32),
            None => (m.aux.device_ptr(), ra),
        };
        let (mut pq, mut pa, mut px, mut pd, mut py) = (m.qs.device_ptr(), aux_ptr, x.q.device_ptr(), x.d.device_ptr(), y.dptr());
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
            let wr = match std::env::var("ASTRAL_MX_WR").ok().and_then(|v| v.parse::<u32>().ok()) {
                Some(w @ (1 | 2 | 4)) => w,
                _ if m.n * slots <= 8192 && m.k >= 4096 => 2,
                _ => 1,
            };
            match wr {
                2 => (&self.fq_mx_w[0], Self::ROWS_PER_BLOCK / 2, m.k + m.k / 8),
                4 => (&self.fq_mx_w[1], Self::ROWS_PER_BLOCK / 4, m.k + m.k / 8),
                _ => (&self.fq_mx, Self::ROWS_PER_BLOCK, m.k + m.k / 8),
            }
        } else if m.ty == GemvType::Nvfp4 && std::env::var_os("ASTRAL_GEMV_V1").is_none() {
            let r = match std::env::var("ASTRAL_GEMV_R").ok().and_then(|v| v.parse::<u32>().ok()) {
                Some(r @ (1 | 2 | 4)) => r,
                _ => 1, // fastest on H100 for every shape measured (Qwen3.8 and Inkling decode)
            };
            let fi = match r {
                1 => 0,
                2 => 1,
                _ => 2,
            };
            // Long rows: more loads in flight per lane (K/32 units over 32 lanes).
            let long = match std::env::var("ASTRAL_GEMV_LONG_U").ok().as_deref() {
                Some("12") => Some(0),
                Some("9") => Some(1),
                Some(_) => None,
                None => None, // measured: no gain over U = 6 (U = 12 is slower)
            };
            let f = match long {
                Some(li) if r == 1 => &self.fq_long[li],
                _ => &self.fq_s[fi],
            };
            (f, Self::ROWS_PER_BLOCK * r, m.k + m.k / 8)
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

    fn check(m: &GemvMatrix, x_len: usize, x_stride: u32, y_len: usize, slots: u32) -> Result<()> {
        if slots == 0 || !x_stride.is_multiple_of(4) {
            return Err(invalid("gemv: need slots > 0 and x_stride % 4 == 0".into()));
        }
        let need_x = (slots as usize - 1) * x_stride as usize + m.k as usize;
        if x_len < need_x || y_len < slots as usize * m.n as usize {
            return Err(invalid(format!("gemv: x {x_len} (need {need_x}) / y {y_len} (need {}) too small", slots * m.n)));
        }
        Ok(())
    }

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
        let st = !rowblock && self.bf16_st && m.ty == GemvType::Bf16 && m.k.is_multiple_of(8) && 4 * m.k <= BF16_ST_MAX_SMEM;
        let (f, cfg) = if rowblock {
            (&self.rb[m.ty.idx()], LaunchConfig { grid: (m.n, slots, 1), block: (256, 1, 1), shared_mem_bytes: 0 })
        } else if st {
            (&self.bf16_st_fn, LaunchConfig { grid: (m.n.div_ceil(2), slots, 1), block: (128, 1, 1), shared_mem_bytes: 4 * m.k })
        } else {
            let w =
                if self.narrow > 0 && matches!(m.ty, GemvType::F32 | GemvType::Bf16 | GemvType::Q8_0) && m.n.div_ceil(Self::ROWS_PER_BLOCK) * slots < 128 { self.narrow } else { Self::ROWS_PER_BLOCK };
            let f = match m.ty {
                GemvType::Q8_0 if m.q6 => &self.f_q6,
                GemvType::Bf16 if self.ilp => &self.f_ilp[0],
                GemvType::Q8_0 if self.ilp => &self.f_ilp[1],
                _ => &self.f[m.ty.idx()],
            };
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

    /// With `on`, F32 / BF16 matrices always take the warp-per-row kernel, so the bits of a slot's output no
    /// longer depend on how many slots share the launch. Otherwise a short, wide matrix takes the block-per-row
    /// kernel when `n * slots < 2048`, which sums in another order (Q4-10a: one-token launches of the Qwen4 P0
    /// session drifted from launches of 128).
    /// Q4-21 (`ASTRAL_Q4_GEMV_ST`): BF16 GEMVs through `astral_gemv_bf16_st`.
    pub fn set_bf16_st(&mut self, on: bool) {
        self.bf16_st = on;
    }

    pub fn set_launch_invariant(&mut self, on: bool) {
        self.launch_invariant = on;
    }

    /// L1 (v3.0.425): whether [`Gemv::launch_ids`] of the BF16 matrix `m` over `slots` slots takes the warp-a-row kernel
    /// (`astral_gemv_bf16`, its ILP form or the narrow block: one sum per row in one order), whose bits
    /// [`crate::qwen4::Qwen4Ops::router_fused`] reproduces; not the block-a-row, shared-rows or staged kernels.
    pub fn bf16_warp_rows(&self, m: &GemvMatrix, slots: u32) -> bool {
        let rowblock = !self.launch_invariant && m.n * slots < 2048 && m.k >= 1024;
        let shared = m.n_mats == 1 && slots > 1 && self.shared_rows > 1 && m.n >= self.shared_min_n;
        let st = self.bf16_st && m.k.is_multiple_of(8) && 4 * m.k <= BF16_ST_MAX_SMEM;
        m.ty == GemvType::Bf16 && !rowblock && !shared && !st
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

    /// L1 (v3.0.425, B class, `ASTRAL_Q4_IQ_DQ=1`): an IQ3_XXS / IQ3_S launch of 1 to 64 slots with int8 activations
    /// (`astral_gemv_<iq>_dq`): slot `s` reads quantised row `s / xdiv` of `x` ([`Gemv::quantize`] or a SwiGLU that quantises;
    /// `x.k == m.k`). Not the bits of [`Gemv::launch_ids`]: the activations' int8 rounding, as the prefill int8 kernels.
    pub fn launch_ids_dq(&self, stream: &Stream, m: &GemvMatrix, x: &QAct, xdiv: u32, y: &mut impl DevMut<f32>, ids: &impl Dev<i32>) -> Result<()> {
        let slots = ids.dlen() as u32;
        let fi = match m.ty {
            GemvType::Iq3Xxs => 0,
            GemvType::Iq3S => 1,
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
        ];
        // L4 (v3.0.436): IQ3_S under ASTRAL_Q4_IQ_DQ3, by window 41: gate_up-like (k >= 1024) a at 9..=32 slots, b above, the dq
        // kernel up to 8; down-like (k < 1024) a at 9..=16 slots, c otherwise. a / b: 16 rows a block, c: 32 (n must divide).
        // L4 (v3.0.441): IQ3_XXS under ASTRAL_Q4_IQ_DQ3X with the same choice.
        let v3 = if ((fi == 1 && self.iq_dq3) || (fi == 0 && self.iq_dq3x)) && m.k.is_multiple_of(512) {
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
            let fv = if fi == 1 { &self.dq3_iq3s } else { &self.dq3_iq3xxs };
            // SAFETY: params match GEMV_IQ3_DQ3_ENTRY in gemv.cu (the GEMV_IQ_DQ_ENTRY list); as below, and n % rows == 0, k % 512
            // == 0 (the kernels' grid has no partial blocks and each lane's 32-unit steps cover whole pairs of IQ3_S / IQ3_XXS blocks).
            return unsafe { fv[vi].launch(cfg, stream, &mut params) };
        }
        let cfg = LaunchConfig { grid: (m.n.div_ceil(Self::ROWS_PER_BLOCK * 2), slots, 1), block: (32 * Self::ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match GEMV_IQ_DQ_ENTRY in gemv.cu; the weight planes were validated at upload, x holds the rows the
        // slots read ((slots - 1) / xdiv < x.slots, k values and k / 32 scales each) and y slots x n values; slots <= 64 (two
        // ballots), device ids clamped to n_mats - 1 in the kernel.
        unsafe { self.dq_iq[fi].launch(cfg, stream, &mut params) }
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
