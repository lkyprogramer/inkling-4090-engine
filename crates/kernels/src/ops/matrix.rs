// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Weight matrices on the device and their formats.

use super::*;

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
    Iq4Xs,
    /// The one k-quant among them: a scale and an offset per 32. Its prefill needs the int8 raw-block kernels ([`IqS8Policy`]).
    Q4K,
}

impl GemvType {
    pub(super) fn idx(self) -> usize {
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
            GemvType::Iq4Xs => 136,
            GemvType::Q4K => 144,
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
            G::Iq4Xs => GemvType::Iq4Xs,
            G::Q4K => GemvType::Q4K,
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
    /// reads `mx_values` (or shared `qs`) with these instead of `aux` (exact to the checkpoint, ~5.6% fewer bytes).
    pub mx_scale: Option<DeviceBuffer<u8>>,
    /// Original MX values only when the NV conversion changed a block. Otherwise both layouts share qs.
    pub mx_values: Option<DeviceBuffer<u8>>,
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
    pub(super) fn plain_rows(&self) -> bool {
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
    pub(super) map: DeviceBuffer<i32>,
    pub(super) ya: DeviceBuffer<f32>,
    pub(super) yb: DeviceBuffer<f32>,
}

/// Tokens a [`SplitHead`] launch holds in its buffers (more run in groups of this many).
pub(super) const SPLIT_SLOTS: u32 = 8;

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
        let qs = if ty.iq_block_bytes().is_some() { DeviceBuffer::from_slice_zero_padded(ctx, qs, 16)? } else { DeviceBuffer::from_slice(ctx, qs)? };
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
            mx_values: None,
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
        Self::from_device_q6(n, k, DeviceBuffer::from_slice(ctx, packed)?, DeviceBuffer::from_slice(ctx, aux)?)
    }

    /// Wraps device-resident packed six-bit planes (`qs` [n][3 k / 4] as [`astral_quant::pack_q6_rows`] writes it,
    /// `aux` [n][k / 32] f16 block scales; k % 32 == 0).
    pub fn from_device_q6(n: u32, k: u32, qs: DeviceBuffer<u8>, aux: DeviceBuffer<u8>) -> Result<Self> {
        let (rows, kk) = (n as usize, k as usize);
        if n == 0 || k == 0 || !k.is_multiple_of(32) || qs.len() != rows * (3 * kk / 4) || aux.len() != rows * (kk / 32 * 2) {
            return Err(invalid(format!("gemv q6 matrix n{n} k{k}: planes {} / {} bytes", qs.len(), aux.len())));
        }
        Ok(Self { ty: GemvType::Q8_0, n, k, n_mats: 1, qs, aux, mat_scale: None, frag: None, mx_scale: None, mx_values: None, tc_head: false, split: None, q6: true })
    }

    /// Wraps device-resident repacked Q8_0 planes (`qs` [n][k], `aux` [n][k / 32 * 2]; k % 32 == 0).
    pub fn from_device_q8(n: u32, k: u32, qs: DeviceBuffer<u8>, aux: DeviceBuffer<u8>) -> Result<Self> {
        let (rq, ra) = GemvType::Q8_0.row_bytes(k);
        let rows = n as usize;
        if n == 0 || k == 0 || !k.is_multiple_of(GemvType::Q8_0.k_multiple()) || qs.len() != rows * rq || aux.len() != rows * ra {
            return Err(invalid(format!("gemv Q8_0 matrix n{n} k{k}: planes {} / {} bytes", qs.len(), aux.len())));
        }
        Ok(Self { ty: GemvType::Q8_0, n, k, n_mats: 1, qs, aux, mat_scale: None, frag: None, mx_scale: None, mx_values: None, tc_head: false, split: None, q6: false })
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
            mx_values: None,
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
            mx_values: None,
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
        let mx_values = self.mx_values.as_ref().map_or(0, |b| b.bytes());
        let mat_scale = self.mat_scale.as_ref().map_or(0, |b| b.bytes());
        mx_values + mat_scale + self.qs.bytes() + self.aux.bytes() + self.frag.as_ref().map_or(0, |(f, s)| f.bytes() + s.bytes()) + self.mx_scale.as_ref().map_or(0, |b| b.bytes()) + split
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
/// L4 (v3.0.478): `astral_gemv_q6_mma_p`'s stages (gemv.cu `Q6P_STAGES`), its dynamic shared memory at 8 tokens (a stage: 16 rows
/// of 208 bytes and 8 tokens' x of 1056; then the 8 warps' sums) and the row blocks below which [`Gemv::launch_q6_mma`] takes it
/// (window v1w1/v1w2: fewer blocks than two an SM gain, 768- and 616-block matrices do not).
pub(super) const Q6P_STAGES: u32 = 4;
pub(super) const Q6P_MAX_SMEM: u32 = Q6P_STAGES * (16 * 208 + 8 * 1056) + 8 * 16 * 8 * 4;
pub(super) const Q6P_MAX_BLOCKS: u32 = 256;
pub(super) const S8W4_SMEM: u32 = 2 * 256 * 144 + 2 * 128 * 16 + 2 * 128 * 8;
/// L4 (v3.0.435): the most rows a six-bit int8 GEMM runs on the packed rows ([`Gemv::launch_q8_s8_l`]); larger ones unpack first.
pub(super) const Q6_S8_FUSED_ROWS: u32 = 1024;
/// Q4-21: dynamic shared memory of `astral_gemm_q8_0_s8_lwn`: two stages of 128 activation and 256 weight rows of 80 bytes, 128 x 4 f32
/// and 256 x 4 f16 scales per chunk buffer.
pub(super) const S8LWN_SMEM: u32 = 2 * 128 * 80 + 2 * 256 * 80 + 2 * 128 * 16 + 2 * 256 * 8;
/// `astral_gemm_bf16_f16_mw`: two stages of 32 + 320 rows of `GL_LD` (40) halves.
pub(super) const BF16_MW_SMEM: u32 = 2 * (32 + 320) * 40 * 2;
/// `astral_gemm_bf16_f16_mw3`: two stages of 32 f16 rows and three of 320 BF16 rows, `GL_LD` (40) halves each.
pub(super) const BF16_MW3_SMEM: u32 = (2 * 32 + 3 * 320) * 40 * 2;
