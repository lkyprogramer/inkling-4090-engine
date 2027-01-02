// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Reading the checkpoint: matrices in the formats the settings ask for, the experts' planes, and the weights of every layer.

use super::*;
use crate::qwen4::draft_ref::DraftSpec;
use astral_loader::safetensors::StTensor;

mod assets;
pub use assets::inspect_assets;

fn to_f32(dtype: &str, b: &[u8], name: &str) -> Result<Vec<f32>> {
    Ok(match dtype {
        "BF16" => b.as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)).collect(),
        "F32" => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        d => return Err(bad(format!("{name}: dtype {d}, expected BF16 or F32"))),
    })
}

pub(super) struct Load<'a> {
    pub(super) set: &'a SafetensorsSet,
    pub(super) ctx: &'a Arc<Context>,
    pub(super) bytes: usize,
    /// Q4-17a: [`Load::dense`] converts to Q8_0 (`ASTRAL_Q4_DENSE=q8`), except the groups in `dense_keep`.
    pub(super) dense_q8: bool,
    pub(super) dense_keep: Vec<String>,
    /// L4 (v3.0.435, `ASTRAL_Q4_DENSE_LOW=g1,g2`, B class): with `dense_q8`, these groups' Q8_0 values are limited to
    /// ±`dense_low_max` (`ASTRAL_Q4_DENSE_LOW_MAX`, default 31: six bits) ([`astral_quant::quantize_bf16_q8_0_planes_into`]).
    pub(super) dense_low: Vec<String>,
    pub(super) dense_low_max: u8,
    /// L4 (v3.0.435, `ASTRAL_Q4_DENSE_Q6=1`): the `dense_low` groups (max ≤ 31) held packed in six bits ([`GemvMatrix::upload_q6`]).
    pub(super) dense_q6: bool,
    /// The largest six-bit matrix's n k (0 without one): [`Weights::q6_max`].
    pub(super) q6_max: usize,
    /// Q4-17Q H-S: routed experts from this GGUF's `blk.L.ffn_{gate,up,down}_exps` (`ASTRAL_Q4_EXPERTS_GGUF`).
    pub(super) experts_gguf: Option<Gguf>,
    /// C1: the trunk's HC mixers' down / inject stacks in Q8_0 (`ASTRAL_Q4_HC_Q8=1`, a numeric change).
    pub(super) hc_q8: bool,
    /// Q4-21 (`ASTRAL_Q4_OVERLAY=<dir>`; Swift): tensors read from this set instead of the checkpoint (same names, dtypes and
    /// shapes), and the names read from it so far.
    pub(super) overlay: Option<&'a SafetensorsSet>,
    pub(super) overlaid: std::sync::Mutex<std::collections::BTreeSet<String>>,
}

/// Q4-17a / Q4-17d: BF16 rows of `k` values (`k` a multiple of 32) appended to `blocks` as Q8_0 blocks, each row
/// quantised from its exact BF16 values in blocks of 32 as ggml's `quantize_row_q8_0_ref`
/// (`astral_quant::quantize_q8_0_into`: `d = amax / 127`, round to nearest, `d` stored as f16).
#[cfg(test)]
pub(crate) fn bf16_rows_q8_0(b: &[u8], k: usize, blocks: &mut Vec<u8>) -> Result<()> {
    if k == 0 || !k.is_multiple_of(32) || !b.len().is_multiple_of(2 * k) {
        return Err(bad(format!("Q8_0 rows: {} bytes are not BF16 rows of {k} values (a multiple of 32)", b.len())));
    }
    let per_row = k / 32 * 34;
    let start = blocks.len();
    blocks.resize(start + b.len() / (2 * k) * per_row, 0u8);
    let mut row = Vec::with_capacity(k);
    for (r, src) in b.chunks_exact(2 * k).enumerate() {
        row.clear();
        row.extend(src.as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)));
        let o = start + r * per_row;
        astral_quant::quantize_q8_0_into(&row, &mut blocks[o..o + per_row])?;
    }
    Ok(())
}

/// L4 (v3.0.435, `ASTRAL_Q4_DENSE_LOW`): [`bf16_rows_q8_0`] with the values limited to ±`max` (1..=127): per block of 32,
/// `d = amax / max`, values rounded to nearest (and clamped to ±`max`), `d` stored as f16. `max` 127 is [`bf16_rows_q8_0`]'s
/// rule; 31 and 15 give the values of a six- and a five-bit format in the Q8_0 layout, so the kernels are unchanged.
#[cfg(test)]
pub(crate) fn bf16_rows_q8_0_max(b: &[u8], k: usize, max: u8, blocks: &mut Vec<u8>) -> Result<()> {
    if k == 0 || !k.is_multiple_of(32) || !b.len().is_multiple_of(2 * k) || !(1..=127).contains(&max) {
        return Err(bad(format!("Q8_0 rows (max {max}): {} bytes are not BF16 rows of {k} values (a multiple of 32)", b.len())));
    }
    let start = blocks.len();
    blocks.resize(start + b.len() / (2 * k) * (k / 32 * 34), 0u8);
    let m = f32::from(max);
    for (bi, (out, src)) in blocks[start..].as_chunks_mut::<34>().0.iter_mut().zip(b.as_chunks::<64>().0).enumerate() {
        let mut g = [0f32; 32];
        for (v, c) in g.iter_mut().zip(src.as_chunks::<2>().0) {
            *v = f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16);
        }
        let mut amax = 0f32;
        for &v in &g {
            if !v.is_finite() {
                return Err(bad(format!("Q8_0 rows (max {max}): non-finite input in block {bi}")));
            }
            amax = amax.max(v.abs());
        }
        let d = amax / m;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = astral_quant::f32_to_f16(d);
        if dh == 0x7c00 || !id.is_finite() {
            return Err(bad(format!("Q8_0 rows (max {max}): non-finite scale or inverse at block {bi}")));
        }
        out[..2].copy_from_slice(&dh.to_le_bytes());
        for (byte, &v) in out[2..].iter_mut().zip(&g) {
            *byte = ((v * id).round().clamp(-m, m) as i8) as u8;
        }
    }
    Ok(())
}

/// L1 (v3.0.422 / v3.0.428): the token ids of `ASTRAL_Q4_DRAFT_VOCAB` (a file of whitespace-separated ids), if set.
fn draft_vocab_ids() -> Result<Option<Vec<u32>>> {
    let Some(p) = astral_core::settings::var_os("ASTRAL_Q4_DRAFT_VOCAB") else { return Ok(None) };
    let txt = std::fs::read_to_string(&p).map_err(|e| bad(format!("ASTRAL_Q4_DRAFT_VOCAB {}: {e}", p.to_string_lossy())))?;
    parse_vocab(&txt).map(Some)
}

/// Check the selected draft rows against both model headers before starting the GPU engine.
pub fn preflight_head(dir: &Path, draft: Option<&Path>) -> Result<()> {
    let head = head_kind()?;
    let ids = draft_vocab_ids()?;
    let vocab = Qwen4Spec::from_file(dir.join("config.json"))?.vocab as usize;
    let spec = draft.map(DraftSpec::from_dir).transpose()?;
    check_head_selection(head, ids.as_deref(), vocab, spec.as_ref())
}

/// Validate `ASTRAL_Q4_EXPERTS_GGUF` headers, `Q4_K` policy flags, and hybrid fallback alignment on CPU before starting the GPU engine.
pub fn preflight_experts(dir: &Path) -> Result<()> {
    let Some(path) = astral_core::settings::var_os("ASTRAL_Q4_EXPERTS_GGUF") else {
        return Ok(());
    };
    let s = Qwen4Spec::from_file(dir.join("config.json"))?;
    let g = Gguf::open(path)?;
    let validated = validate_experts_gguf(&g, &s, astral_kernels::ops::IqS8Policy::from_settings())?;
    if validated.summary.has_base_fallback() {
        check_nvfp4_alignment(&s)?;
    }
    Ok(())
}

fn check_head_selection(head: HeadKind, ids: Option<&[u32]>, vocab: usize, draft: Option<&DraftSpec>) -> Result<()> {
    let low = astral_core::settings::var("ASTRAL_Q4_DENSE_LOW").unwrap_or_default();
    let packed = astral_core::settings::var("ASTRAL_Q4_DENSE_Q6").as_deref() == Ok("1") && low.split(',').any(|g| g == "lm_head");
    check_head_vocab(head, packed, ids, vocab, draft.is_some())?;
    if let Some(spec) = draft {
        crate::qwen4::draft::validate_vocab(spec.vocab, vocab)?;
        if let Some(&id) = ids.and_then(|ids| ids.last())
            && id as usize >= spec.vocab
        {
            return Err(bad(format!("ASTRAL_Q4_DRAFT_VOCAB: largest id {id} outside draft vocabulary {}", spec.vocab)));
        }
    }
    Ok(())
}

fn parse_vocab(txt: &str) -> Result<Vec<u32>> {
    let mut ids = txt.split_ascii_whitespace().map(|w| w.parse::<u32>().map_err(|_| bad(format!("ASTRAL_Q4_DRAFT_VOCAB: token id {w}")))).collect::<Result<Vec<u32>>>()?;
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

fn head_kind() -> Result<HeadKind> {
    match astral_core::settings::var("ASTRAL_Q4_HEAD").as_deref() {
        Err(_) | Ok("" | "dense") => Ok(HeadKind::Dense),
        Ok("nvfp4") => Ok(HeadKind::Nvfp4),
        Ok("hybrid") => Ok(HeadKind::Hybrid),
        Ok(v) => Err(bad(format!("ASTRAL_Q4_HEAD={v} (dense, nvfp4 or hybrid)"))),
    }
}

fn check_head_vocab(head: HeadKind, packed_head: bool, ids: Option<&[u32]>, vocab: usize, with_draft: bool) -> Result<()> {
    if !with_draft && head != HeadKind::Hybrid {
        return Ok(());
    }
    let Some(ids) = ids else {
        if head == HeadKind::Hybrid {
            return Err(bad("ASTRAL_Q4_HEAD=hybrid needs ASTRAL_Q4_DRAFT_VOCAB (build one with `astral build-draft-vocab`, or set ASTRAL_Q4_HEAD=nvfp4)".into()));
        }
        return Ok(());
    };
    if head == HeadKind::Dense && packed_head {
        return Err(bad("ASTRAL_Q4_DRAFT_VOCAB cannot gather a Q6 lm_head: remove lm_head from ASTRAL_Q4_DENSE_LOW".into()));
    }
    if ids.is_empty() || (with_draft && ids.len() < astral_kernels::dspark::DF2_TOPK as usize) || ids.last().is_some_and(|&id| id as usize >= vocab) || (head == HeadKind::Hybrid && ids.len() >= vocab)
    {
        return Err(bad(format!("ASTRAL_Q4_DRAFT_VOCAB: {} distinct ids (largest {:?}) for {vocab} tokens", ids.len(), ids.last())));
    }
    Ok(())
}

/// L1 (v3.0.427 / v3.0.428, `ASTRAL_Q4_HEAD`): the LM head's format.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadKind {
    /// As the dense trunk matrices (`ASTRAL_Q4_DENSE`).
    Dense,
    /// Every row NVFP4 on tensor cores (B class).
    Nvfp4,
    /// The `ASTRAL_Q4_DRAFT_VOCAB` rows as the Q8_0 head's, every other row NVFP4 on tensor cores (B class).
    Hybrid,
}

fn check_overlay(base: &StTensor, over: &StTensor) -> Result<()> {
    if over.dtype != base.dtype || over.shape != base.shape {
        return Err(bad(format!("overlay {}: {} {:?} where the checkpoint has {} {:?}", base.name, over.dtype, over.shape, base.dtype, base.shape)));
    }
    Ok(())
}

pub(super) struct StackedQuant {
    pub(super) vals: Vec<u8>,
    pub(super) sc: Vec<u8>,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) q6_elems: usize,
}

pub(super) fn stack_bf16_quant_planes(mut read: impl FnMut(&str) -> Result<(String, Vec<u64>, Vec<u8>)>, names: &[String], max: u8, pack_q6: bool, threads: usize) -> Result<StackedQuant> {
    let (mut vals, mut sc, mut n, mut k) = (Vec::new(), Vec::new(), 0u64, 0u64);
    for name in names {
        let (dtype, shape, b) = read(name)?;
        let [rows, cols] = shape.as_slice() else { return Err(bad(format!("{name}: shape {shape:?}"))) };
        if dtype != "BF16" || (k != 0 && k != *cols) || *cols == 0 || !cols.is_multiple_of(32) || rows.checked_mul(*cols).and_then(|v| v.checked_mul(2)) != Some(b.len() as u64) {
            return Err(bad(format!("{name}: {dtype} {shape:?}, {} bytes (expected BF16 with {k} columns, a multiple of 32)", b.len())));
        }
        k = *cols;
        n = n.checked_add(*rows).ok_or_else(|| bad(format!("{name}: stacked row count overflows")))?;
        let cols = usize::try_from(k).map_err(|_| bad(format!("{name}: row width {k} overflows")))?;
        let (v0, s0) = (vals.len(), sc.len());
        sc.resize(s0 + b.len() / 32, 0);
        if pack_q6 {
            vals.resize(v0 + b.len() / 8 * 3, 0);
            astral_quant::quantize_bf16_q6_planes_into(&b, cols, max, threads, &mut vals[v0..], &mut sc[s0..])?;
        } else {
            vals.resize(v0 + b.len() / 2, 0);
            astral_quant::quantize_bf16_q8_0_planes_into(&b, cols, max, threads, &mut vals[v0..], &mut sc[s0..])?;
        }
    }
    let n = u32::try_from(n).map_err(|_| bad(format!("Q8 stack: row count {n} overflows")))?;
    let k = u32::try_from(k).map_err(|_| bad(format!("Q8 stack: row width {k} overflows")))?;
    let q6_elems = if pack_q6 { (n as usize).checked_mul(k as usize).ok_or_else(|| bad(format!("Q6 stack: element count {n}x{k} overflows")))? } else { 0 };
    Ok(StackedQuant { vals, sc, n, k, q6_elems })
}

impl Load<'_> {
    pub(super) fn full(name: &str) -> String {
        if name == "lm_head.weight" || name.starts_with("mtp.") {
            name.to_string()
        } else {
            format!("{PREFIX}{name}")
        }
    }

    pub(super) fn read(&self, name: &str) -> Result<(String, Vec<u64>, Vec<u8>)> {
        let full = Self::full(name);
        let t = self.set.tensor(&full).ok_or_else(|| bad(format!("missing tensor {full}")))?;
        if let Some(o) = self.overlay
            && let Some(v) = o.tensor(&full)
        {
            check_overlay(t, v)?;
            self.overlaid.lock().map_err(|_| bad("overlay lock".into()))?.insert(full.clone());
            return Ok((v.dtype.clone(), v.shape.clone(), o.read(&full, 4 << 30)?));
        }
        let (dtype, shape) = (t.dtype.clone(), t.shape.clone());
        Ok((dtype, shape, self.set.read(&full, 4 << 30)?))
    }

    fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        let (dtype, _, b) = self.read(name)?;
        to_f32(&dtype, &b, name)
    }

    /// A vector on the device; `plus_one`: an RMSNorm weight of the model's `1 + w` form.
    pub(super) fn vec(&mut self, name: &str, plus_one: bool) -> Result<DeviceBuffer<f32>> {
        let mut v = self.f32s(name)?;
        if plus_one {
            v.iter_mut().for_each(|x| *x += 1.0);
        }
        self.bytes += v.len() * 4;
        DeviceBuffer::from_slice(self.ctx, &v)
    }

    /// A BF16 tensor's raw values on the device.
    pub(super) fn bf16(&mut self, name: &str) -> Result<DeviceBuffer<u16>> {
        let (dtype, _, b) = self.read(name)?;
        if dtype != "BF16" {
            return Err(bad(format!("{name}: dtype {dtype}, expected BF16")));
        }
        let v: Vec<u16> = b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        self.bytes += b.len();
        DeviceBuffer::from_slice(self.ctx, &v)
    }

    /// BF16 matrices with the same columns stacked by rows into one GEMV matrix.
    pub(super) fn mat(&mut self, names: &[String]) -> Result<GemvMatrix> {
        let (mut raw, mut n, mut k) = (Vec::new(), 0u64, 0u64);
        for name in names {
            let (dtype, shape, b) = self.read(name)?;
            let [rows, cols] = shape.as_slice() else { return Err(bad(format!("{name}: shape {shape:?}"))) };
            if dtype != "BF16" || (k != 0 && k != *cols) {
                return Err(bad(format!("{name}: {dtype} {shape:?} (expected BF16 with {k} columns)")));
            }
            k = *cols;
            n += rows;
            raw.extend_from_slice(&b);
        }
        let m = GemvMatrix::upload(self.ctx, GemvType::Bf16, n as u32, k as u32, 1, &raw, &[], None)?;
        self.bytes += m.bytes();
        Ok(m)
    }

    /// Q4-17a: [`Self::mat`] for a dense trunk matrix; with `ASTRAL_Q4_DENSE=q8` the same stack in Q8_0, each row
    /// quantised from its exact BF16 values in blocks of 32 as ggml's `quantize_row_q8_0_ref`
    /// (`astral_quant::quantize_q8_0_into`: `d = amax / 127`, round to nearest, `d` stored as f16).
    /// `group` (`lm_head`, `gdn`, `qsa`, `shared`, `ple`) stays BF16 when `ASTRAL_Q4_DENSE_KEEP` lists it (ablations).
    pub(super) fn dense(&mut self, group: &str, names: &[String]) -> Result<GemvMatrix> {
        if !self.dense_q8 || self.dense_keep.iter().any(|g| g == group) {
            return self.mat(names);
        }
        if self.dense_low.iter().any(|g| g == group) {
            return self.q8_stack(names, self.dense_low_max, self.dense_q6);
        }
        self.q8(names)
    }

    /// L4 (v3.0.435): [`Self::q8`] with the values limited to ±`max` ([`astral_quant::quantize_bf16_q8_0_planes_into`] or [`astral_quant::quantize_bf16_q6_planes_into`]; `ASTRAL_Q4_DENSE_LOW`).
    fn q8_stack(&mut self, names: &[String], max: u8, pack_q6: bool) -> Result<GemvMatrix> {
        let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16);
        let stacked = stack_bf16_quant_planes(|name| self.read(name), names, max, pack_q6, threads)?;
        let m = if pack_q6 {
            self.q6_max = self.q6_max.max(stacked.q6_elems);
            GemvMatrix::upload_q6(self.ctx, stacked.n, stacked.k, &stacked.vals, &stacked.sc)?
        } else {
            GemvMatrix::upload(self.ctx, GemvType::Q8_0, stacked.n, stacked.k, 1, &stacked.vals, &stacked.sc, None)?
        };
        self.bytes += m.bytes();
        Ok(m)
    }

    /// L1 (v3.0.427, `ASTRAL_Q4_HEAD=nvfp4`, B class): the BF16 matrix `name` quantised to NVFP4 at load
    /// ([`astral_quant::quantize_bf16_nvfp4`]) and uploaded as tensor-core tiles ([`GemvMatrix::upload_head_tc`]).
    fn head_nvfp4(&mut self, name: &str) -> Result<GemvMatrix> {
        let (dtype, shape, b) = self.read(name)?;
        let [rows, cols] = shape.as_slice() else { return Err(bad(format!("{name}: shape {shape:?}"))) };
        if dtype != "BF16" || !cols.is_multiple_of(64) || b.len() as u64 != rows * cols * 2 {
            return Err(bad(format!("{name}: {dtype} {shape:?}, {} bytes (expected BF16 with a multiple of 64 columns)", b.len())));
        }
        let (n, k) = (*rows as usize, *cols as usize);
        let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16);
        let p = astral_quant::quantize_bf16_nvfp4(&b, n, k, threads)?;
        drop(b);
        let m = GemvMatrix::upload_head_tc(self.ctx, n as u32, k as u32, &p.qs, &p.aux, p.mat_scale)?;
        self.bytes += m.bytes();
        Ok(m)
    }

    /// L1 (v3.0.428, `ASTRAL_Q4_HEAD=hybrid`, B class): the BF16 matrix `name` split by rows: the rows `ids` in Q8_0, quantised as
    /// [`Self::q8`] quantises them (the same bits as those rows of the Q8_0 head), every other row NVFP4 as [`Self::head_nvfp4`]
    /// (its matrix factor from those rows' largest value), as one [`GemvMatrix::upload_head_split`] matrix.
    fn head_hybrid(&mut self, name: &str, ids: &[u32]) -> Result<GemvMatrix> {
        let (dtype, shape, b) = self.read(name)?;
        let [rows, cols] = shape.as_slice() else { return Err(bad(format!("{name}: shape {shape:?}"))) };
        let (n, k) = (*rows as usize, *cols as usize);
        if dtype != "BF16" || !k.is_multiple_of(64) || b.len() != n * k * 2 {
            return Err(bad(format!("{name}: {dtype} {shape:?}, {} bytes (expected BF16 with a multiple of 64 columns)", b.len())));
        }
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() || ids.len() >= n || ids.last().is_some_and(|&t| t as usize >= n) {
            return Err(bad(format!("{name}: {} Q8_0 rows (largest {:?}) of {n}", ids.len(), ids.last())));
        }
        let mut in_q8 = vec![false; n];
        for &t in &ids {
            in_q8[t as usize] = true;
        }
        let rest: Vec<u32> = (0..n as u32).filter(|&t| !in_q8[t as usize]).collect();
        let gather = |set: &[u32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(set.len() * k * 2);
            for &t in set {
                out.extend_from_slice(&b[t as usize * k * 2..(t as usize + 1) * k * 2]);
            }
            out
        };
        let (ba, bb) = (gather(&ids), gather(&rest));
        drop(b);
        let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16);
        let (qs, sc) = astral_quant::quantize_bf16_q8_0_planes(&ba, k, 127, threads)?;
        drop(ba);
        let q8 = GemvMatrix::upload(self.ctx, GemvType::Q8_0, ids.len() as u32, k as u32, 1, &qs, &sc, None)?;
        drop((qs, sc));
        let p = astral_quant::quantize_bf16_nvfp4(&bb, rest.len(), k, threads)?;
        drop(bb);
        let nv = GemvMatrix::upload_head_tc(self.ctx, rest.len() as u32, k as u32, &p.qs, &p.aux, p.mat_scale)?;
        let m = GemvMatrix::upload_head_split(self.ctx, n as u32, q8, nv, ids)?;
        self.bytes += m.bytes();
        Ok(m)
    }

    /// The BF16 stack `names` as one Q8_0 matrix (see [`Self::dense`]).
    fn q8(&mut self, names: &[String]) -> Result<GemvMatrix> {
        self.q8_stack(names, 127, false)
    }

    /// The routed experts of one layer as two NVFP4 stacks: `gate_up` (`[gate inter | up inter][hidden]`
    /// per expert) and `down` (`[hidden][inter]`), each expert's `weight_scale_2` its matrix scale.
    pub(super) fn experts(&mut self, base: &str, experts: usize, inter: usize, hidden: usize) -> Result<(GemvMatrix, GemvMatrix)> {
        let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16);
        let p = load_experts_planes(self.set, self.overlay, &self.overlaid, base, experts, inter, hidden, threads)?;
        let gate_up = GemvMatrix::upload(self.ctx, GemvType::Nvfp4, 2 * inter as u32, hidden as u32, experts as u32, &p.gq, &p.ga, Some(&p.gs))?;
        let down = GemvMatrix::upload(self.ctx, GemvType::Nvfp4, hidden as u32, inter as u32, experts as u32, &p.dq, &p.da, Some(&p.ds))?;
        self.bytes += gate_up.bytes() + down.bytes();
        Ok((gate_up, down))
    }

    /// Q4-17Q H-S: the routed experts of a layer as the GGUF's raw IQ blocks (no requantisation): `gate_up` stacks each
    /// expert's gate rows then its up rows (one type, as llama.cpp's quantiser keeps them), `down` is the tensor as stored;
    /// no matrix scale (the blocks hold absolute values). Experts keep the checkpoint's order. A part the file leaves to
    /// the checkpoint ([`BASE_EXPERTS`]) is loaded as [`Self::experts`] loads it.
    fn experts_iq(&mut self, src: &LayerExperts, base: &str, experts: usize, inter: usize, hidden: usize) -> Result<(GemvMatrix, GemvMatrix)> {
        let g = self.experts_gguf.as_ref().ok_or_else(|| bad("no experts GGUF".into()))?;
        let q4k = [src.gate_up.as_ref().map(|x| x.2), src.down.as_ref().map(|x| x.1)].contains(&Some(GemvType::Q4K));
        if q4k && !astral_kernels::ops::IqS8Policy::from_settings().eligible(GemvType::Q4K, 64, 256) {
            return Err(bad(Q4K_POLICY_ERR.into()));
        }
        let gate_up = match &src.gate_up {
            None => None,
            Some((gt, ut, ty)) => {
                let pe = inter * ty.row_bytes(hidden as u32).0;
                let (gb, ub) = (g.read_tensor(gt)?, g.read_tensor(ut)?);
                if gb.len() != experts * pe || ub.len() != experts * pe {
                    return Err(bad(format!("{} / {}: {} / {} bytes, expected {}", gt.name, ut.name, gb.len(), ub.len(), experts * pe)));
                }
                let mut gq = Vec::with_capacity(2 * experts * pe);
                for e in 0..experts {
                    gq.extend_from_slice(&gb[e * pe..(e + 1) * pe]);
                    gq.extend_from_slice(&ub[e * pe..(e + 1) * pe]);
                }
                Some(GemvMatrix::upload(self.ctx, *ty, 2 * inter as u32, hidden as u32, experts as u32, &gq, &[], None)?)
            }
        };
        let down = match &src.down {
            None => None,
            Some((dt, ty)) => Some(GemvMatrix::upload(self.ctx, *ty, hidden as u32, inter as u32, experts as u32, &g.read_tensor(dt)?, &[], None)?),
        };
        let (gate_up, down) = match (gate_up, down) {
            (Some(gu), Some(d)) => (gu, d),
            (gu, d) => {
                let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).min(16);
                let p = load_experts_planes_parts(self.set, self.overlay, &self.overlaid, base, experts, inter, hidden, threads, gu.is_none(), d.is_none())?;
                let nv = |rows: usize, cols: usize, q: &[u8], a: &[u8], s: &[f32]| GemvMatrix::upload(self.ctx, GemvType::Nvfp4, rows as u32, cols as u32, experts as u32, q, a, Some(s));
                (gu.map_or_else(|| nv(2 * inter, hidden, &p.gq, &p.ga, &p.gs), Ok)?, d.map_or_else(|| nv(hidden, inter, &p.dq, &p.da, &p.ds), Ok)?)
            }
        };
        self.bytes += gate_up.bytes() + down.bytes();
        Ok((gate_up, down))
    }
}

/// Metadata key of an experts GGUF: the names of the trunk's expert tensors the file leaves out on purpose, which then come
/// from the NVFP4 checkpoint. A tensor that is neither in the file nor listed is an error, and so is a listed one that is there.
pub(super) const BASE_EXPERTS: &str = "astral.qwen4.base_experts";

pub(super) const Q4K_POLICY_ERR: &str = "Q4_K experts need ASTRAL_Q4_IQ_S8=1, ASTRAL_Q4_IQ_T128=1 and ASTRAL_Q4_IQ_RAW=1";

/// Where one trunk layer's routed experts come from: `None` is the checkpoint.
pub(super) struct LayerExperts {
    /// Gate, up and their common type.
    pub(super) gate_up: Option<(astral_loader::TensorInfo, astral_loader::TensorInfo, GemvType)>,
    pub(super) down: Option<(astral_loader::TensorInfo, GemvType)>,
}

/// Verified header summary for an `ASTRAL_Q4_EXPERTS_GGUF` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ExpertsGgufSummary {
    pub(super) layers: usize,
    pub(super) gguf_tensors: usize,
    pub(super) base_fallback_tensors: usize,
    pub(super) base_fallback_layers: usize,
    pub(super) tensor_types: std::collections::BTreeMap<String, usize>,
    pub(super) has_q4k: bool,
}

impl ExpertsGgufSummary {
    pub(super) fn has_base_fallback(&self) -> bool {
        self.base_fallback_tensors > 0
    }
}

pub(super) struct ValidatedExpertsGguf {
    pub(super) table: Vec<LayerExperts>,
    pub(super) summary: ExpertsGgufSummary,
}

pub(super) fn check_nvfp4_alignment(s: &Qwen4Spec) -> Result<()> {
    // GemvMatrix::upload consumes gate/up with k=hidden and down with k=inter.
    if !s.hidden.is_multiple_of(64) || !s.moe.inter.is_multiple_of(64) {
        return Err(bad("NVFP4 expert hidden and intermediate sizes must be multiples of 64".into()));
    }
    Ok(())
}

pub(super) fn summarize_experts_gguf(table: &[LayerExperts]) -> ExpertsGgufSummary {
    let mut gguf_tensors = 0usize;
    let mut base_fallback_tensors = 0usize;
    let mut base_fallback_layers = 0usize;
    let mut tensor_types = std::collections::BTreeMap::<String, usize>::new();
    let mut has_q4k = false;
    for layer in table {
        let mut layer_fallback = false;
        match &layer.gate_up {
            Some((_, _, ty)) => {
                gguf_tensors += 2;
                *tensor_types.entry(format!("{ty:?}")).or_default() += 2;
                has_q4k |= *ty == GemvType::Q4K;
            }
            None => {
                base_fallback_tensors += 2;
                layer_fallback = true;
            }
        }
        match &layer.down {
            Some((_, ty)) => {
                gguf_tensors += 1;
                *tensor_types.entry(format!("{ty:?}")).or_default() += 1;
                has_q4k |= *ty == GemvType::Q4K;
            }
            None => {
                base_fallback_tensors += 1;
                layer_fallback = true;
            }
        }
        if layer_fallback {
            base_fallback_layers += 1;
        }
    }
    ExpertsGgufSummary { layers: table.len(), gguf_tensors, base_fallback_tensors, base_fallback_layers, tensor_types, has_q4k }
}

/// Shared CPU header validator for `ASTRAL_Q4_EXPERTS_GGUF`: parses the expert table,
/// summarizes `astral.qwen4.base_experts` fallback coverage, and enforces `Q4_K` policy flags.
pub(super) fn validate_experts_gguf(g: &Gguf, s: &Qwen4Spec, policy: astral_kernels::ops::IqS8Policy) -> Result<ValidatedExpertsGguf> {
    let table = expert_table(g, s.n_layers() as usize, s.moe.experts as usize, s.moe.inter as usize, s.hidden as usize)?;
    let summary = summarize_experts_gguf(&table);
    if summary.has_q4k && !policy.eligible(GemvType::Q4K, 64, 256) {
        return Err(bad(Q4K_POLICY_ERR.into()));
    }
    Ok(ValidatedExpertsGguf { table, summary })
}

/// The experts of every trunk layer, from the tensor headers only (the offline plane report and the device upload read the same table).
pub(super) fn expert_table(g: &Gguf, layers: usize, experts: usize, inter: usize, hidden: usize) -> Result<Vec<LayerExperts>> {
    let mut base = std::collections::BTreeSet::new();
    if let Some(v) = g.get(BASE_EXPERTS) {
        for n in v.as_array().ok_or_else(|| bad(format!("{BASE_EXPERTS}: want an array of tensor names")))? {
            let n = n.as_str().ok_or_else(|| bad(format!("{BASE_EXPERTS}: want an array of tensor names")))?;
            if !base.insert(n) {
                return Err(bad(format!("{BASE_EXPERTS}: {n} twice")));
            }
        }
    }
    let mut part = |li: usize, n: &str, dims: [usize; 3]| -> Result<Option<(astral_loader::TensorInfo, GemvType)>> {
        let name = format!("blk.{li}.ffn_{n}_exps.weight");
        let Some(ti) = g.tensor(&name) else {
            return if base.remove(name.as_str()) { Ok(None) } else { Err(bad(format!("experts GGUF: no {name}, and {BASE_EXPERTS} does not list it"))) };
        };
        let ty = GemvType::from_iq(ti.ty).ok_or_else(|| bad(format!("{name}: {:?} is not an IQ type", ti.ty)))?;
        if ti.dims.iter().map(|&d| d as usize).ne(dims) {
            return Err(bad(format!("{name}: dims {:?}, expected {dims:?}", ti.dims)));
        }
        Ok(Some((ti.clone(), ty)))
    };
    let mut out = Vec::with_capacity(layers);
    for li in 0..layers {
        let gate_up = match (part(li, "gate", [hidden, inter, experts])?, part(li, "up", [hidden, inter, experts])?) {
            (None, None) => None,
            (Some((g, gty)), Some((u, uty))) if gty == uty => Some((g, u, gty)),
            (g, u) => return Err(bad(format!("layer {li}: gate {:?} and up {:?} differ", g.map(|x| x.1), u.map(|x| x.1)))),
        };
        out.push(LayerExperts { gate_up, down: part(li, "down", [inter, hidden, experts])? });
    }
    if let Some(n) = base.first() {
        return Err(bad(format!("{BASE_EXPERTS}: {n} is in the file, or is no expert tensor of the trunk")));
    }
    Ok(out)
}

pub(super) struct ExpertPlanes {
    pub(super) gq: Vec<u8>,
    pub(super) ga: Vec<u8>,
    pub(super) gs: Vec<f32>,
    pub(super) dq: Vec<u8>,
    pub(super) da: Vec<u8>,
    pub(super) ds: Vec<f32>,
}

const MAX_EXPERT_TENSOR_BYTES: u64 = 4 << 30;

fn locate_with_overlay<'a>(set: &'a SafetensorsSet, overlay: Option<&'a SafetensorsSet>, overlaid: &mut Vec<String>, name: &str) -> Result<(&'a SafetensorsSet, TensorLoc)> {
    let full = Load::full(name);
    let base_loc = set.locate(&full).ok_or_else(|| bad(format!("missing tensor {full}")))?;
    if let Some(o) = overlay
        && let Some(ov_loc) = o.locate(&full)
    {
        check_overlay(base_loc.tensor(), ov_loc.tensor())?;
        overlaid.push(full);
        return Ok((o, ov_loc));
    }
    Ok((set, base_loc))
}

fn read_located_into(set: &SafetensorsSet, overlay: Option<&SafetensorsSet>, overlaid: &mut Vec<String>, name: &str, buf: &mut Vec<u8>) -> Result<()> {
    let (src, loc) = locate_with_overlay(set, overlay, overlaid, name)?;
    let len = loc.tensor().len;
    if len > MAX_EXPERT_TENSOR_BYTES {
        return Err(AstralError::Invalid(format!("safetensors set: {}: {len} bytes exceeds the {MAX_EXPERT_TENSOR_BYTES}-byte limit", loc.tensor().name)));
    }
    buf.resize(len as usize, 0);
    src.read_located(&loc, 0, buf)
}

fn read_located_f32(set: &SafetensorsSet, overlay: Option<&SafetensorsSet>, overlaid: &mut Vec<String>, name: &str) -> Result<f32> {
    let (src, loc) = locate_with_overlay(set, overlay, overlaid, name)?;
    let len = loc.tensor().len;
    if len != 4 {
        return Err(bad(format!("{name}: {len} bytes")));
    }
    let mut b = [0u8; 4];
    src.read_located(&loc, 0, &mut b)?;
    Ok(f32::from_le_bytes(b))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_experts_planes(
    set: &SafetensorsSet,
    overlay: Option<&SafetensorsSet>,
    overlaid: &std::sync::Mutex<std::collections::BTreeSet<String>>,
    base: &str,
    experts: usize,
    inter: usize,
    hidden: usize,
    threads: usize,
) -> Result<ExpertPlanes> {
    load_experts_planes_parts(set, overlay, overlaid, base, experts, inter, hidden, threads, true, true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_experts_planes_parts(
    set: &SafetensorsSet,
    overlay: Option<&SafetensorsSet>,
    overlaid: &std::sync::Mutex<std::collections::BTreeSet<String>>,
    base: &str,
    experts: usize,
    inter: usize,
    hidden: usize,
    threads: usize,
    load_gate_up: bool,
    load_down: bool,
) -> Result<ExpertPlanes> {
    if experts == 0 || (!load_gate_up && !load_down) {
        return Ok(ExpertPlanes { gq: Vec::new(), ga: Vec::new(), gs: Vec::new(), dq: Vec::new(), da: Vec::new(), ds: Vec::new() });
    }
    if !hidden.is_multiple_of(16) || !inter.is_multiple_of(16) {
        return Err(bad(format!("experts {base}: inter {inter} and hidden {hidden} must be multiples of 16")));
    }
    let proj_q = inter * hidden / 2;
    let proj_a = inter * hidden / 16;
    let gu_q = 2 * proj_q;
    let gu_a = 2 * proj_a;
    let (mut gq, mut ga, mut gs) = if load_gate_up { (vec![0u8; experts * gu_q], vec![0u8; experts * gu_a], vec![0f32; experts]) } else { (Vec::new(), Vec::new(), Vec::new()) };
    let (mut dq, mut da, mut ds) = if load_down { (vec![0u8; experts * proj_q], vec![0u8; experts * proj_a], vec![0f32; experts]) } else { (Vec::new(), Vec::new(), Vec::new()) };

    let workers = threads.clamp(1, 16).min(experts);
    let chunk = experts.div_ceil(workers);
    let lost = || bad("experts load: a worker panicked".into());

    let run_chunk = |e0: usize, count: usize, gq_c: &mut [u8], ga_c: &mut [u8], gs_c: &mut [f32], dq_c: &mut [u8], da_c: &mut [u8], ds_c: &mut [f32]| -> Result<Vec<String>> {
        let mut w_buf = Vec::with_capacity(proj_q);
        let mut s_buf = Vec::with_capacity(proj_a);
        let mut local_overlaid = Vec::new();
        for i in 0..count {
            let e = e0 + i;
            let b = format!("{base}.{e}");

            if load_gate_up {
                let (gate_q, up_q) = gq_c[i * gu_q..(i + 1) * gu_q].split_at_mut(proj_q);
                let (gate_a, up_a) = ga_c[i * gu_a..(i + 1) * gu_a].split_at_mut(proj_a);

                let gp = format!("{b}.gate_proj");
                read_located_into(set, overlay, &mut local_overlaid, &format!("{gp}.weight"), &mut w_buf)?;
                read_located_into(set, overlay, &mut local_overlaid, &format!("{gp}.weight_scale"), &mut s_buf)?;
                let g_s2 = read_located_f32(set, overlay, &mut local_overlaid, &format!("{gp}.weight_scale_2"))?;
                modelopt_nvfp4_to_planes_into(&w_buf, &s_buf, g_s2, inter, hidden, gate_q, gate_a)?;

                let up = format!("{b}.up_proj");
                read_located_into(set, overlay, &mut local_overlaid, &format!("{up}.weight"), &mut w_buf)?;
                read_located_into(set, overlay, &mut local_overlaid, &format!("{up}.weight_scale"), &mut s_buf)?;
                let u_s2 = read_located_f32(set, overlay, &mut local_overlaid, &format!("{up}.weight_scale_2"))?;
                modelopt_nvfp4_to_planes_into(&w_buf, &s_buf, u_s2, inter, hidden, up_q, up_a)?;

                if g_s2.to_bits() != u_s2.to_bits() {
                    return Err(AstralError::Invalid(format!("stack nvfp4: mat_scale {g_s2} and {u_s2} differ")));
                }
                gs_c[i] = g_s2;
            }

            if load_down {
                let dp = format!("{b}.down_proj");
                read_located_into(set, overlay, &mut local_overlaid, &format!("{dp}.weight"), &mut w_buf)?;
                read_located_into(set, overlay, &mut local_overlaid, &format!("{dp}.weight_scale"), &mut s_buf)?;
                let d_s2 = read_located_f32(set, overlay, &mut local_overlaid, &format!("{dp}.weight_scale_2"))?;
                modelopt_nvfp4_to_planes_into(&w_buf, &s_buf, d_s2, hidden, inter, &mut dq_c[i * proj_q..(i + 1) * proj_q], &mut da_c[i * proj_a..(i + 1) * proj_a])?;
                ds_c[i] = d_s2;
            }
        }
        Ok(local_overlaid)
    };

    let overlaid_chunks: Vec<Result<Vec<String>>> = if workers == 1 {
        vec![run_chunk(0, experts, &mut gq, &mut ga, &mut gs, &mut dq, &mut da, &mut ds)]
    } else {
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            let mut gq_rest = gq.as_mut_slice();
            let mut ga_rest = ga.as_mut_slice();
            let mut gs_rest = gs.as_mut_slice();
            let mut dq_rest = dq.as_mut_slice();
            let mut da_rest = da.as_mut_slice();
            let mut ds_rest = ds.as_mut_slice();
            for e0 in (0..experts).step_by(chunk) {
                let count = (experts - e0).min(chunk);
                let (gq_c, ga_c, gs_c) = if load_gate_up {
                    let (gq_c, r) = gq_rest.split_at_mut(count * gu_q);
                    gq_rest = r;
                    let (ga_c, r) = ga_rest.split_at_mut(count * gu_a);
                    ga_rest = r;
                    let (gs_c, r) = gs_rest.split_at_mut(count);
                    gs_rest = r;
                    (gq_c, ga_c, gs_c)
                } else {
                    (&mut [][..], &mut [][..], &mut [][..])
                };
                let (dq_c, da_c, ds_c) = if load_down {
                    let (dq_c, r) = dq_rest.split_at_mut(count * proj_q);
                    dq_rest = r;
                    let (da_c, r) = da_rest.split_at_mut(count * proj_a);
                    da_rest = r;
                    let (ds_c, r) = ds_rest.split_at_mut(count);
                    ds_rest = r;
                    (dq_c, da_c, ds_c)
                } else {
                    (&mut [][..], &mut [][..], &mut [][..])
                };
                handles.push(s.spawn(move || run_chunk(e0, count, gq_c, ga_c, gs_c, dq_c, da_c, ds_c)));
            }
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(lost()))).collect()
        })
    };

    let mut all_overlaid = Vec::new();
    for res in overlaid_chunks {
        all_overlaid.extend(res?);
    }
    if !all_overlaid.is_empty() {
        overlaid.lock().map_err(|_| bad("overlay lock".into()))?.extend(all_overlaid);
    }
    Ok(ExpertPlanes { gq, ga, gs, dq, da, ds })
}

/// Q4-13M: the MTP block on the device: its layer (the BF16 experts quantised to NVFP4 on load, one factor per expert
/// and projection), the input projections and norms (`1 + w` applied), the head mixer.
pub(super) struct MtpWeights {
    pub(super) layer: Layer,
    pub(super) fc_e: GemvMatrix,
    pub(super) fc_h: GemvMatrix,
    pub(super) enorm: DeviceBuffer<f32>,
    pub(super) hnorm: DeviceBuffer<f32>,
    pub(super) head: Hc,
    pub(super) bytes: usize,
}

impl MtpWeights {
    pub(super) fn load(l: &mut Load, s: &Qwen4Spec) -> Result<Self> {
        let (h, st, r) = (s.hidden as usize, s.hc.streams as usize, s.hc.lowrank as usize);
        let start = l.bytes;
        let hc = |l: &mut Load, base: &str, inject: bool| -> Result<Hc> {
            let mut dz = vec![format!("{base}.input_mix_weight_down.weight")];
            if inject {
                dz.push(format!("{base}.block_inject_weight.weight"));
            }
            let hc = Hc { norm: l.vec(&format!("{base}.hc_norm.weight"), true)?, dz: l.mat(&dz)?, up: l.bf16(&format!("{base}.input_mix_weight_up.weight"))?, inject };
            if hc.up.len() != st * h * r || hc.dz.n as usize != r + if inject { st } else { 0 } {
                return Err(bad(format!("{base}: up {} values, down/inject {} rows", hc.up.len(), hc.dz.n)));
            }
            Ok(hc)
        };
        let a = "mtp.layers.0.self_attn";
        let mixer = Mixer::Qsa {
            wqkvi: l.mat(&[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight"), format!("{a}.indexer.index_qk_proj.weight")])?,
            wo: l.mat(&[format!("{a}.o_proj.weight")])?,
            q_norm: l.vec(&format!("{a}.q_norm.weight"), true)?,
            k_norm: l.vec(&format!("{a}.k_norm.weight"), true)?,
            iq_norm: l.vec(&format!("{a}.indexer.q_layernorm.weight"), true)?,
            ik_norm: l.vec(&format!("{a}.indexer.k_layernorm.weight"), true)?,
        };
        let m = "mtp.layers.0.mlp";
        let (ne, inter) = (s.moe.experts as usize, s.moe.inter as usize);
        let quant = |name: &str, rows: usize, k: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<f32>)> {
            let (mut qs, mut aux, mut sc) = (Vec::with_capacity(ne * rows * k / 2), Vec::with_capacity(ne * rows * k / 16), Vec::with_capacity(ne));
            for e in 0..ne {
                let x = fused_expert_f32(l.set, name, e, rows, k)?;
                let (w, sb, s2) = mtp_expert_nvfp4(&x, rows, k)?;
                let p = modelopt_nvfp4_to_planes(&w, &sb, s2, rows, k)?;
                qs.extend_from_slice(&p.qs);
                aux.extend_from_slice(&p.aux);
                sc.push(p.mat_scale);
            }
            Ok((qs, aux, sc))
        };
        let (gq, ga, gs) = quant(&format!("{m}.experts.gate_up_proj"), 2 * inter, h)?;
        let (dq, da, ds) = quant(&format!("{m}.experts.down_proj"), h, inter)?;
        let gate_up = GemvMatrix::upload(l.ctx, GemvType::Nvfp4, 2 * inter as u32, h as u32, ne as u32, &gq, &ga, Some(&gs))?;
        let down = GemvMatrix::upload(l.ctx, GemvType::Nvfp4, h as u32, inter as u32, ne as u32, &dq, &da, Some(&ds))?;
        l.bytes += gate_up.bytes() + down.bytes();
        let moe = Moe {
            router: l.mat(&[format!("{m}.gate.weight")])?,
            gate_up,
            down,
            shared_gu: l.mat(&[format!("{m}.shared_expert.gate_proj.weight"), format!("{m}.shared_expert.up_proj.weight"), format!("{m}.shared_expert_gate.weight")])?,
            shared_down: l.mat(&[format!("{m}.shared_expert.down_proj.weight")])?,
        };
        let layer = Layer { ple: None, attn_hc: hc(l, "mtp.layers.0.attn_hyper_connection", true)?, mixer, mlp_hc: hc(l, "mtp.layers.0.mlp_hyper_connection", true)?, moe };
        let head = hc(l, "mtp.hyper_connection_mixer", false)?;
        let w = MtpWeights {
            layer,
            fc_e: l.mat(&["mtp.fc_embedding.weight".to_string()])?,
            fc_h: l.mat(&["mtp.fc_hidden.weight".to_string()])?,
            enorm: l.vec("mtp.pre_fc_norm_embedding.weight", true)?,
            hnorm: l.vec("mtp.pre_fc_norm_hidden.weight", true)?,
            head,
            bytes: 0,
        };
        if w.enorm.len() != h || w.hnorm.len() != st * h || w.fc_e.n as usize != h || w.fc_e.k as usize != h || w.fc_h.n as usize != h || w.fc_h.k as usize != h {
            return Err(bad(format!("MTP input shapes: enorm {}, hnorm {}, fc_embedding {}x{}, fc_hidden {}x{}", w.enorm.len(), w.hnorm.len(), w.fc_e.n, w.fc_e.k, w.fc_h.n, w.fc_h.k)));
        }
        Ok(MtpWeights { bytes: l.bytes - start, ..w })
    }
}

/// Q4-13M: the attached MTP draft: weights, the block's QSA state, and its buffers.
pub(super) struct MtpDraft {
    pub(super) w: MtpWeights,
    pub(super) norm: HNorm,
    pub(super) depth: usize,
    pub(super) state: MixState,
    /// The last launch's final trunk streams, `[tmax][streams * hidden]`.
    pub(super) th: DeviceBuffer<f32>,
    /// The block's input streams for the next MTP launch, `[tmax][streams * hidden]`.
    pub(super) hin: DeviceBuffer<f32>,
    /// The trunk's streams of the last committed position (valid once a token was committed).
    pub(super) carry: DeviceBuffer<f32>,
    pub(super) has_carry: bool,
    /// The block's output streams of the last row it ran (the next self-fed step's input).
    pub(super) selfh: DeviceBuffer<f32>,
    /// `fc_embedding . enorm(e)` per row, `[tmax][hidden]`.
    pub(super) ep: DeviceBuffer<f32>,
    /// 1.0 per row and stream (the per-stream add of `ep` through `hc_inject`), and zero ids for the
    /// `fc_hidden` GEMV over every stream row.
    pub(super) ones: DeviceBuffer<f32>,
    pub(super) zids: DeviceBuffer<i32>,
    /// One embedding row (single-row launches).
    pub(super) emb1: DeviceBuffer<u16>,
}

impl MtpDraft {
    pub(super) fn state_bytes(&self) -> u64 {
        let MixState::Qsa { kv, raw, bkeys } = &self.state else { return 0 };
        [
            kv.bytes(),
            raw.bytes() + bkeys.bytes(),
            self.th.bytes() + self.hin.bytes(),
            self.carry.bytes() + self.selfh.bytes(),
            self.ep.bytes(),
            self.ones.bytes() + self.zids.bytes(),
            self.emb1.bytes(),
        ]
        .iter()
        .map(|&b| b as u64)
        .sum()
    }
}

/// A gated residual: per-stream norm, `[down; inject]` as one GEMV, `up` for the mix kernel.
pub(super) struct Hc {
    pub(super) norm: DeviceBuffer<f32>,
    pub(super) dz: GemvMatrix,
    pub(super) up: DeviceBuffer<u16>,
    pub(super) inject: bool,
}

pub(super) struct Ple {
    pub(super) key: GemvMatrix,
    pub(super) value: GemvMatrix,
    pub(super) nk: DeviceBuffer<f32>,
    pub(super) nq: DeviceBuffer<f32>,
    pub(super) nc: DeviceBuffer<f32>,
    pub(super) conv: DeviceBuffer<f32>,
    pub(super) hash: PleHash,
    /// M4-E: the table's parts (`…ngram_embedding.shard_{i}.weight`), located once at load.
    pub(super) parts: Vec<TensorLoc>,
    pub(super) rows_per_part: usize,
    /// M4-E: threads that read a launch's rows (`ASTRAL_Q4_PLE_READERS`, 1 to 64, default 8).
    pub(super) readers: usize,
    pub(super) scale: f32,
}

// One a layer, never moved about: boxing the larger one would only add a hop.
#[allow(clippy::large_enum_variant)]
pub(super) enum Mixer {
    Gdn {
        /// [in_proj_qkv; in_proj_z].
        wqkvz: GemvMatrix,
        /// [in_proj_a; in_proj_b].
        wab: GemvMatrix,
        conv: DeviceBuffer<f32>,
        neg_a: DeviceBuffer<f32>,
        dt_bias: DeviceBuffer<f32>,
        norm: DeviceBuffer<f32>,
        out: GemvMatrix,
    },
    Qsa {
        /// [q_proj (query, gate per head); k_proj; v_proj; indexer.index_qk_proj].
        wqkvi: GemvMatrix,
        wo: GemvMatrix,
        q_norm: DeviceBuffer<f32>,
        k_norm: DeviceBuffer<f32>,
        iq_norm: DeviceBuffer<f32>,
        ik_norm: DeviceBuffer<f32>,
    },
}

pub(super) struct Moe {
    pub(super) router: GemvMatrix,
    pub(super) gate_up: GemvMatrix,
    pub(super) down: GemvMatrix,
    /// [shared gate_proj; shared up_proj; shared_expert_gate].
    pub(super) shared_gu: GemvMatrix,
    pub(super) shared_down: GemvMatrix,
}

pub(super) struct Layer {
    pub(super) ple: Option<Ple>,
    pub(super) attn_hc: Hc,
    pub(super) mixer: Mixer,
    pub(super) mlp_hc: Hc,
    pub(super) moe: Moe,
}

pub struct Weights {
    pub spec: Qwen4Spec,
    pub(super) set: Arc<SafetensorsSet>,
    /// Pre-located `embed_tokens.weight` tensor handle for unmapped `read_located` reads.
    pub(super) emb_loc: TensorLoc,
    pub(super) layers: Vec<Layer>,
    pub(super) final_hc: Hc,
    pub(super) lm_head: GemvMatrix,
    pub(super) draft_ids: Option<Vec<u32>>,
    /// Device bytes of the weights.
    pub bytes: usize,
    /// Q4-17a: the dense trunk matrices' format, "bf16" (as released) or "q8" (`ASTRAL_Q4_DENSE=q8`): GDN
    /// `in_proj_qkv` / `in_proj_z` / `out_proj`, QSA q / k / v / indexer / o, the shared expert (with its gate row),
    /// the PLE key / value projections and lm_head. HC mixers, the router, GDN `in_proj_a` / `in_proj_b` and the MTP
    /// block stay BF16. With `ASTRAL_Q4_DENSE_KEEP` (ablations) "q8 keep <groups>": those groups stay BF16.
    pub dense: String,
    /// Q4-17e: with `ASTRAL_Q4_ARENA=1` the weights were carved from one VMM range (`Context::bump_scope`):
    /// (bytes carved, bytes of physical memory mapped); none with one `cuMemAlloc` per tensor plane (the default).
    pub arena: Option<(usize, usize)>,
    /// Q4-17Q: the routed experts' formats, "nvfp4" (the checkpoint) or "gguf" with the per-layer type counts.
    pub experts: String,
    /// L4 (v3.0.435, `ASTRAL_Q4_DENSE_Q6=1`): the largest six-bit matrix's n k (0 without one), the size of each stream's
    /// prefill unpack workspace ([`Gemv::reserve_q6_workspace`]), so that no first prefill grows one.
    pub(super) q6_max: usize,
}

impl Weights {
    pub(super) fn validate_shapes(s: &Qwen4Spec) -> Result<()> {
        if s.eos.is_empty() {
            return Err(bad("PLE requires a nonempty eos_token_id".into()));
        }
        if s.qsa.head_dim != astral_kernels::qwen4::Q4_HD || s.gdn.key_dim != 128 || s.gdn.value_dim != 128 || s.gdn.conv_kernel != 4 || s.qsa.index_kv_heads != 1 {
            return Err(bad(format!("unsupported shapes: QSA head {} GDN {}x{} conv {} indexer kv heads {}", s.qsa.head_dim, s.gdn.key_dim, s.gdn.value_dim, s.gdn.conv_kernel, s.qsa.index_kv_heads)));
        }
        Ok(())
    }

    /// Loads the release checkpoint in `dir`; `progress(layer)` after each layer.
    pub fn load(ctx: &Arc<Context>, dir: &Path, mut progress: impl FnMut(usize)) -> Result<Self> {
        let spec = Qwen4Spec::from_file(dir.join("config.json"))?;
        let set = Arc::new(SafetensorsSet::open(dir)?);
        let emb_loc = set.locate(&format!("{PREFIX}embed_tokens.weight")).ok_or_else(|| bad(format!("no tensor {PREFIX}embed_tokens.weight")))?;
        let s = spec.clone();
        let (h, st, r) = (s.hidden as usize, s.hc.streams as usize, s.hc.lowrank as usize);
        Self::validate_shapes(&s)?;
        // Q4-17a (default bf16): ASTRAL_Q4_DENSE=q8 loads the dense trunk matrices in Q8_0 (see Weights::dense).
        let dense_q8 = match astral_core::settings::var("ASTRAL_Q4_DENSE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("bf16") => false,
            Ok("q8") => true,
            v => return Err(bad(format!("ASTRAL_Q4_DENSE={v:?}: want bf16 or q8"))),
        };
        // ASTRAL_Q4_DENSE_KEEP=g1,g2 (with q8): those groups stay BF16.
        const GROUPS: [&str; 5] = ["lm_head", "gdn", "qsa", "shared", "ple"];
        let dense_keep: Vec<String> = match astral_core::settings::var("ASTRAL_Q4_DENSE_KEEP") {
            Ok(v) if !v.is_empty() => v.split(',').map(str::to_string).collect(),
            _ => Vec::new(),
        };
        if let Some(g) = dense_keep.iter().find(|g| !GROUPS.contains(&g.as_str())) {
            return Err(bad(format!("ASTRAL_Q4_DENSE_KEEP: unknown group {g:?} (want {GROUPS:?})")));
        }
        if !dense_q8 && !dense_keep.is_empty() {
            return Err(bad("ASTRAL_Q4_DENSE_KEEP needs ASTRAL_Q4_DENSE=q8".into()));
        }
        // L4 (v3.0.435, default unset, B class): ASTRAL_Q4_DENSE_LOW=g1,g2 (with q8) limits those groups' Q8_0 values to
        // ±ASTRAL_Q4_DENSE_LOW_MAX (default 31) (see Load::q8_stack).
        let dense_low: Vec<String> = match astral_core::settings::var("ASTRAL_Q4_DENSE_LOW") {
            Ok(v) if !v.is_empty() => v.split(',').map(str::to_string).collect(),
            _ => Vec::new(),
        };
        if let Some(g) = dense_low.iter().find(|g| !GROUPS.contains(&g.as_str()) || dense_keep.contains(*g)) {
            return Err(bad(format!("ASTRAL_Q4_DENSE_LOW: group {g:?} unknown or kept BF16 (want {GROUPS:?})")));
        }
        if !dense_low.is_empty() && !dense_q8 {
            return Err(bad("ASTRAL_Q4_DENSE_LOW needs ASTRAL_Q4_DENSE=q8".into()));
        }
        let dense_low_max = match astral_core::settings::var("ASTRAL_Q4_DENSE_LOW_MAX").as_deref() {
            Err(std::env::VarError::NotPresent) => 31u8,
            Ok(v) => v.parse::<u8>().ok().filter(|m| (1..=127).contains(m)).ok_or_else(|| bad(format!("ASTRAL_Q4_DENSE_LOW_MAX={v:?}: want 1..=127")))?,
            Err(e) => return Err(bad(format!("ASTRAL_Q4_DENSE_LOW_MAX: {e}"))),
        };
        // L4 (v3.0.435, default 0): ASTRAL_Q4_DENSE_Q6=1 holds the ASTRAL_Q4_DENSE_LOW groups packed in six bits (the same values,
        // so the same outputs; decode reads about a quarter fewer bytes of them). Needs ASTRAL_Q4_DENSE_LOW_MAX <= 31.
        let dense_q6 = match astral_core::settings::var("ASTRAL_Q4_DENSE_Q6").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            v => return Err(bad(format!("ASTRAL_Q4_DENSE_Q6={v:?}: want 0 or 1"))),
        };
        if dense_q6 && (dense_low.is_empty() || dense_low_max > 31) {
            return Err(bad("ASTRAL_Q4_DENSE_Q6=1 needs ASTRAL_Q4_DENSE_LOW and ASTRAL_Q4_DENSE_LOW_MAX <= 31".into()));
        }
        let dense = if !dense_q8 {
            "bf16".to_string()
        } else if dense_keep.is_empty() {
            "q8".to_string()
        } else {
            format!("q8 keep {}", dense_keep.join(","))
        };
        let dense = if dense_low.is_empty() { dense } else { format!("{dense} low {} max {dense_low_max}{}", dense_low.join(","), if dense_q6 { " packed q6" } else { "" }) };
        // Q4-17e (default 0): ASTRAL_Q4_ARENA=1 carves every weight allocation from one reserved VMM range instead of
        // one cuMemAlloc per tensor plane, so planes share their 2 MiB granules. The values are the same bits; only
        // the addresses (256-byte aligned, as cuMemAlloc) and the rounding change. Nothing else is allocated while
        // the scope is open: every buffer made here is a weight kept for the session.
        let arena = match astral_core::settings::var("ASTRAL_Q4_ARENA").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            v => return Err(bad(format!("ASTRAL_Q4_ARENA={v:?}: want 0 or 1"))),
        };
        let head = head_kind()?;
        let ids = draft_vocab_ids()?;
        check_head_vocab(head, false, ids.as_deref(), s.vocab as usize, false)?;
        if astral_core::settings::var("ASTRAL_Q4_HC_Q8").as_deref() == Ok("1") && astral_core::settings::var("ASTRAL_Q4_PF_F16S").as_deref() == Ok("1") {
            return Err(bad("ASTRAL_Q4_HC_Q8=1 requires ASTRAL_Q4_PF_F16S=0".into()));
        }
        // Q4-17Q H-S (default unset): ASTRAL_Q4_EXPERTS_GGUF=<file> loads the routed experts of every trunk layer from
        // that GGUF's IQ blocks instead of the NVFP4 checkpoint (a numeric change, gated by H0), but for the tensors its
        // metadata leaves to the checkpoint (BASE_EXPERTS); the MTP block's experts stay as they are.
        // Validate headers, Q4_K policy flags, and checkpoint fallback alignment on CPU before reserving the VMM arena.
        let experts_gguf = astral_core::settings::var_os("ASTRAL_Q4_EXPERTS_GGUF").map(Gguf::open).transpose()?;
        let expert_src = experts_gguf.as_ref().map(|g| validate_experts_gguf(g, &s, astral_kernels::ops::IqS8Policy::from_settings())).transpose()?;
        if expert_src.as_ref().is_none_or(|v| v.summary.has_base_fallback()) {
            check_nvfp4_alignment(&s)?;
        }
        let scope = if arena { Some(ctx.bump_scope(ctx.mem_info()?.1)?) } else { None };
        // C1 (default 0): ASTRAL_Q4_HC_Q8=1 loads the trunk's HC down / inject stacks (and the final mixer's) in Q8_0.
        let hc_q8 = match astral_core::settings::var("ASTRAL_Q4_HC_Q8").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            v => return Err(bad(format!("ASTRAL_Q4_HC_Q8={v:?}: want 0 or 1"))),
        };
        let dense = if hc_q8 { format!("{dense} + hc q8") } else { dense };
        // Q4-21 (default unset; Swift): ASTRAL_Q4_OVERLAY=<dir> (a safetensors set) replaces the checkpoint's tensors of the
        // same names (a numeric change); every overlay tensor must be one the load reads.
        let overlay = astral_core::settings::var_os("ASTRAL_Q4_OVERLAY").map(SafetensorsSet::open).transpose()?;
        let mut l =
            Load { set: &set, ctx, bytes: 0, dense_q8, dense_keep, dense_low, dense_low_max, dense_q6, q6_max: 0, experts_gguf, hc_q8, overlay: overlay.as_ref(), overlaid: Default::default() };
        let mut expert_types = std::collections::BTreeMap::<String, usize>::new();
        let hc = |l: &mut Load, base: &str, inject: bool| -> Result<Hc> {
            let mut dz = vec![format!("{base}.input_mix_weight_down.weight")];
            if inject {
                dz.push(format!("{base}.block_inject_weight.weight"));
            }
            let hc =
                Hc { norm: l.vec(&format!("{base}.hc_norm.weight"), true)?, dz: if l.hc_q8 { l.q8(&dz)? } else { l.mat(&dz)? }, up: l.bf16(&format!("{base}.input_mix_weight_up.weight"))?, inject };
            if hc.up.len() != st * h * r || hc.dz.n as usize != r + if inject { st } else { 0 } {
                return Err(bad(format!("{base}: up {} values, down/inject {} rows", hc.up.len(), hc.dz.n)));
            }
            Ok(hc)
        };
        let mut layers = Vec::with_capacity(s.layers.len());
        for (li, kind) in s.layers.iter().enumerate() {
            let b = format!("layers.{li}");
            let ple = if li as u32 == s.ple.layer {
                let p = &s.ple;
                let e = format!("{b}.ple.ple_embedding");
                let i64s = |l: &Load, n: &str| -> Result<Vec<i64>> { Ok(l.read(&format!("{e}.{n}"))?.2.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect()) };
                let hash = PleHash {
                    ngram: p.ngram as usize,
                    heads_per_ngram: p.heads_per_ngram as usize,
                    eos: i64::from(*s.eos.first().ok_or_else(|| bad("no eos_token_id".into()))?),
                    multipliers: i64s(&l, "layer_multipliers")?,
                    head_sizes: i64s(&l, "ngram_heads_vocab_sizes")?,
                    head_offsets: i64s(&l, "ngram_heads_offsets")?,
                };
                let table = format!("{PREFIX}{e}.ngram_embedding");
                let t0 = set.tensor(&format!("{table}.shard_0.weight")).ok_or_else(|| bad(format!("no {table}.shard_0.weight")))?;
                if t0.dtype != "F8_E4M3" || t0.shape.get(1).copied() != Some(u64::from(p.head_dim())) {
                    return Err(bad(format!("PLE table shard 0: {} {:?}", t0.dtype, t0.shape)));
                }
                let rows_per_part = t0.shape[0] as usize;
                let problems = hash.problems(u64::from(s.vocab), u64::from(p.parts) * rows_per_part as u64, p.vocab_divisible_by);
                if !problems.is_empty() {
                    return Err(bad(format!("PLE hash constants: {problems:?}")));
                }
                let parts = (0..p.parts)
                    .map(|i| {
                        let n = format!("{table}.shard_{i}.weight");
                        set.locate(&n).filter(|l| l.tensor().dtype == t0.dtype && l.tensor().shape == t0.shape).ok_or_else(|| bad(format!("PLE table part {n}: missing or unlike shard 0")))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let readers = match astral_core::settings::var_os("ASTRAL_Q4_PLE_READERS") {
                    None => 8,
                    Some(v) => v.to_str().and_then(|x| x.parse::<usize>().ok()).filter(|n| (1..=64).contains(n)).ok_or_else(|| bad(format!("ASTRAL_Q4_PLE_READERS={v:?}: 1 to 64")))?,
                };
                let scale = l.f32s(&format!("{e}.ngram_embedding.weight_scale"))?;
                Some(Ple {
                    key: l.dense("ple", &[format!("{b}.ple.key_proj.weight")])?,
                    value: l.dense("ple", &[format!("{b}.ple.value_proj.weight")])?,
                    nk: l.vec(&format!("{b}.ple.norm_key.weight"), true)?,
                    nq: l.vec(&format!("{b}.ple.norm_query.weight"), true)?,
                    nc: l.vec(&format!("{b}.ple.norm_conv.weight"), true)?,
                    conv: l.vec(&format!("{b}.ple.conv1d.weight"), false)?,
                    hash,
                    parts,
                    rows_per_part,
                    readers,
                    scale: *scale.first().ok_or_else(|| bad("empty PLE weight_scale".into()))?,
                })
            } else {
                None
            };
            let mixer = match kind {
                LayerKind::Gdn => {
                    let a = format!("{b}.linear_attn");
                    let a_log = l.f32s(&format!("{a}.A_log"))?;
                    let neg_a: Vec<f32> = a_log.iter().map(|x| -x.exp()).collect();
                    Mixer::Gdn {
                        wqkvz: l.dense("gdn", &[format!("{a}.in_proj_qkv.weight"), format!("{a}.in_proj_z.weight")])?,
                        wab: l.mat(&[format!("{a}.in_proj_a.weight"), format!("{a}.in_proj_b.weight")])?,
                        conv: l.vec(&format!("{a}.conv1d.weight"), false)?,
                        neg_a: DeviceBuffer::from_slice(ctx, &neg_a)?,
                        dt_bias: l.vec(&format!("{a}.dt_bias"), false)?,
                        norm: l.vec(&format!("{a}.norm.weight"), false)?,
                        out: l.dense("gdn", &[format!("{a}.out_proj.weight")])?,
                    }
                }
                LayerKind::Qsa => {
                    let a = format!("{b}.self_attn");
                    Mixer::Qsa {
                        wqkvi: l.dense("qsa", &[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight"), format!("{a}.indexer.index_qk_proj.weight")])?,
                        wo: l.dense("qsa", &[format!("{a}.o_proj.weight")])?,
                        q_norm: l.vec(&format!("{a}.q_norm.weight"), true)?,
                        k_norm: l.vec(&format!("{a}.k_norm.weight"), true)?,
                        iq_norm: l.vec(&format!("{a}.indexer.q_layernorm.weight"), true)?,
                        ik_norm: l.vec(&format!("{a}.indexer.k_layernorm.weight"), true)?,
                    }
                }
            };
            let m = format!("{b}.mlp");
            let base = format!("{m}.experts");
            let (gate_up, down) = match &expert_src {
                Some(v) => l.experts_iq(&v.table[li], &base, s.moe.experts as usize, s.moe.inter as usize, h)?,
                None => l.experts(&base, s.moe.experts as usize, s.moe.inter as usize, h)?,
            };
            *expert_types.entry(format!("{:?}/{:?}", gate_up.ty, down.ty)).or_default() += 1;
            let moe = Moe {
                router: l.mat(&[format!("{m}.gate.weight")])?,
                gate_up,
                down,
                shared_gu: l.dense("shared", &[format!("{m}.shared_expert.gate_proj.weight"), format!("{m}.shared_expert.up_proj.weight"), format!("{m}.shared_expert_gate.weight")])?,
                shared_down: l.dense("shared", &[format!("{m}.shared_expert.down_proj.weight")])?,
            };
            layers.push(Layer { ple, attn_hc: hc(&mut l, &format!("{b}.attn_hyper_connection"), true)?, mixer, mlp_hc: hc(&mut l, &format!("{b}.mlp_hyper_connection"), true)?, moe });
            progress(li);
        }
        let final_hc = hc(&mut l, "hyper_connection_mixer", false)?;
        // L1 (v3.0.427, B class): ASTRAL_Q4_HEAD=nvfp4 quantises the LM head to NVFP4 at load and runs it on tensor cores
        // (gemv.cu astral_gemv_nvfp4_tc: half the bytes of the Q8_0 head, the same bits for any number of tokens a launch).
        // L1 (v3.0.428, B class): ASTRAL_Q4_HEAD=hybrid keeps the ASTRAL_Q4_DRAFT_VOCAB rows as the Q8_0 head's and runs the others
        // in NVFP4 on tensor cores (HX35: the all-NVFP4 head moved the target's top token often enough to cost 3-4% of the drafts).
        let lm_head = match head {
            HeadKind::Dense => l.dense("lm_head", &["lm_head.weight".to_string()])?,
            HeadKind::Nvfp4 => l.head_nvfp4("lm_head.weight")?,
            HeadKind::Hybrid => {
                let ids = ids.as_deref().ok_or_else(|| bad("ASTRAL_Q4_HEAD=hybrid needs ASTRAL_Q4_DRAFT_VOCAB (build one with `astral build-draft-vocab`, or set ASTRAL_Q4_HEAD=nvfp4)".into()))?;
                l.head_hybrid("lm_head.weight", ids)?
            }
        };
        let bytes = l.bytes;
        let dense = match &overlay {
            None => dense,
            Some(o) => {
                let used = l.overlaid.lock().map_err(|_| bad("overlay lock".into()))?;
                let unused: Vec<&str> = o.names().filter(|n| !used.contains(*n)).collect();
                if !unused.is_empty() {
                    return Err(bad(format!("ASTRAL_Q4_OVERLAY: {} tensors the load does not read, e.g. {:?}", unused.len(), &unused[..unused.len().min(4)])));
                }
                format!("{dense} + overlay {}", used.len())
            }
        };
        let dense = match head {
            HeadKind::Dense => dense,
            HeadKind::Nvfp4 => format!("{dense} + head nvfp4"),
            HeadKind::Hybrid => format!("{dense} + head hybrid"),
        };
        let arena = scope.map(astral_gpu::BumpScope::finish).transpose()?;
        let experts = match &l.experts_gguf {
            None => "nvfp4".to_string(),
            Some(_) => format!("gguf {}", expert_types.iter().map(|(t, n)| format!("{t} x{n}")).collect::<Vec<_>>().join(", ")),
        };
        Ok(Self { spec, set: set.clone(), emb_loc, layers, final_hc, lm_head, draft_ids: ids, bytes, dense, arena, experts, q6_max: l.q6_max })
    }
}

#[cfg(test)]
mod expert_tests {
    use super::*;
    use astral_loader::Value;
    use astral_quant::GgmlType::{self, Iq3S, Iq3Xxs};

    /// Two layers of one expert, 256 wide: `tensors` are (layer, part, type), `base` the names left to the checkpoint.
    fn table(tensors: &[(usize, &str, GgmlType)], base: Option<Value>) -> Result<Vec<LayerExperts>> {
        let t = tensors.iter().map(|(l, n, ty)| (format!("blk.{l}.ffn_{n}_exps.weight"), vec![256, 256, 1], *ty)).collect();
        let meta = base.map(|v| (BASE_EXPERTS.to_string(), v)).into_iter().collect();
        let g = Gguf::converted("experts".into(), meta, t, Box::new(|_| Err(bad("headers only".into()))))?;
        expert_table(&g, 2, 1, 256, 256)
    }

    fn names(n: &[&str]) -> Option<Value> {
        Some(Value::Array(n.iter().map(|s| Value::Str(format!("blk.{s}_exps.weight"))).collect()))
    }

    #[test]
    fn a_part_comes_from_the_checkpoint_only_when_the_file_says_so() {
        let all = [(0, "gate", Iq3S), (0, "up", Iq3S), (0, "down", Iq3Xxs), (1, "gate", Iq3Xxs), (1, "up", Iq3Xxs), (1, "down", Iq3S)];
        let t = table(&all, None).unwrap();
        assert!(t.iter().all(|l| l.gate_up.is_some() && l.down.is_some()));
        assert_eq!((t[0].gate_up.as_ref().unwrap().2, t[1].down.as_ref().unwrap().1), (GemvType::Iq3S, GemvType::Iq3S));

        let t = table(&all[..5], names(&["1.ffn_down"])).unwrap();
        assert!(t[0].down.is_some() && t[1].gate_up.is_some() && t[1].down.is_none());
        let t = table(&all[..3], names(&["1.ffn_gate", "1.ffn_up", "1.ffn_down"])).unwrap();
        assert!(t[0].gate_up.is_some() && t[1].gate_up.is_none() && t[1].down.is_none());

        let err = |t: &[(usize, &str, GgmlType)], b| table(t, b).err().expect("refused").to_string();
        assert!(err(&all[..5], None).contains("does not list it"));
        assert!(err(&all, names(&["1.ffn_down"])).contains("is in the file"));
        assert!(err(&all, names(&["2.ffn_down"])).contains("no expert tensor"));
        assert!(err(&all[..5], names(&["1.ffn_down", "1.ffn_down"])).contains("twice"));
        assert!(err(&all[..5], Some(Value::Str("blk.1.ffn_down_exps.weight".into()))).contains("array"));
        let half = [all[0], all[1], all[2], all[3], all[5]];
        assert!(err(&half, names(&["1.ffn_up"])).contains("differ"));
        let mixed = [all[0], (0, "up", Iq3Xxs), all[2], all[3], all[4], all[5]];
        assert!(err(&mixed, None).contains("differ"));
    }

    fn tiny_spec() -> Qwen4Spec {
        let mut cfg = crate::qwen4::config::tests::release();
        cfg["text_config"]["layer_types"] = serde_json::json!(["linear_attention", "linear_attention"]);
        cfg["text_config"]["num_hidden_layers"] = serde_json::json!(2);
        cfg["text_config"]["hidden_size"] = serde_json::json!(256);
        cfg["text_config"]["ple_embed_dim"] = serde_json::json!(256);
        cfg["text_config"]["moe_intermediate_size"] = serde_json::json!(256);
        cfg["text_config"]["num_experts"] = serde_json::json!(1);
        cfg["text_config"]["num_experts_per_tok"] = serde_json::json!(1);
        Qwen4Spec::from_value(&cfg).unwrap()
    }

    fn gguf(tensors: &[(usize, &str, GgmlType)], base: Option<Value>) -> Gguf {
        let t = tensors.iter().map(|(l, n, ty)| (format!("blk.{l}.ffn_{n}_exps.weight"), vec![256, 256, 1], *ty)).collect();
        let meta = base.map(|v| (BASE_EXPERTS.to_string(), v)).into_iter().collect();
        Gguf::converted("experts".into(), meta, t, Box::new(|_| Err(bad("headers only".into())))).unwrap()
    }

    #[test]
    fn q4k_preflight_requires_s8_t128_and_raw_flags() {
        use astral_kernels::ops::IqS8Policy;
        use astral_quant::GgmlType::Q4K;

        let s = tiny_spec();
        let off = IqS8Policy { s8: false, t128: false, raw: false, lb: false };
        let valid_q4k = IqS8Policy { s8: true, t128: true, raw: true, lb: false };

        // Pure non-Q4_K GGUF passes even with all IQ S8 policy flags disabled.
        let iq3 = gguf(&[(0, "gate", Iq3S), (0, "up", Iq3S), (0, "down", Iq3Xxs), (1, "gate", Iq3Xxs), (1, "up", Iq3Xxs), (1, "down", Iq3S)], None);
        let v = validate_experts_gguf(&iq3, &s, off).unwrap();
        assert!(!v.summary.has_q4k);
        assert!(!v.summary.has_base_fallback());
        assert_eq!((v.summary.layers, v.summary.gguf_tensors, v.summary.base_fallback_tensors, v.summary.base_fallback_layers), (2, 6, 0, 0));

        // Q4_K in either gate_up or down requires s8, t128, and raw.
        for tensors in [
            [(0, "gate", Q4K), (0, "up", Q4K), (0, "down", Iq3S), (1, "gate", Iq3S), (1, "up", Iq3S), (1, "down", Iq3S)],
            [(0, "gate", Iq3S), (0, "up", Iq3S), (0, "down", Iq3S), (1, "gate", Iq3S), (1, "up", Iq3S), (1, "down", Q4K)],
        ] {
            let g = gguf(&tensors, None);
            for missing in
                [IqS8Policy { s8: false, t128: true, raw: true, lb: true }, IqS8Policy { s8: true, t128: false, raw: true, lb: true }, IqS8Policy { s8: true, t128: true, raw: false, lb: true }]
            {
                let err = validate_experts_gguf(&g, &s, missing).err().expect("missing Q4_K policy flag").to_string();
                assert!(err.contains(Q4K_POLICY_ERR), "{err}");
            }
            let ok = validate_experts_gguf(&g, &s, valid_q4k).unwrap();
            assert!(ok.summary.has_q4k);
        }

        // Hybrid base_experts fallback summary counts layers and tensors accurately.
        let hybrid = gguf(&[(0, "gate", Iq3S), (0, "up", Iq3S), (0, "down", Iq3S), (1, "gate", Iq3S), (1, "up", Iq3S)], names(&["1.ffn_down"]));
        let ok = validate_experts_gguf(&hybrid, &s, off).unwrap();
        assert!(ok.summary.has_base_fallback());
        assert_eq!((ok.summary.gguf_tensors, ok.summary.base_fallback_tensors, ok.summary.base_fallback_layers), (5, 1, 1));
    }
}

#[cfg(test)]
mod head_tests {
    use super::*;

    #[test]
    fn ple_requires_an_eos_token_before_loading() {
        let mut config = crate::qwen4::config::tests::release();
        assert!(Weights::validate_shapes(&Qwen4Spec::from_value(&config).unwrap()).is_ok());
        config["text_config"]["eos_token_id"] = serde_json::json!([]);
        let err = Weights::validate_shapes(&Qwen4Spec::from_value(&config).unwrap()).unwrap_err();
        assert!(err.to_string().contains("eos_token_id"));
    }

    #[test]
    fn hybrid_rows_must_fit_the_draft_even_when_the_target_is_larger() {
        let d = DraftSpec::from_value(&crate::qwen4::draft_ref::tests::release_config()).unwrap();
        let mut ids = (0..16).collect::<Vec<u32>>();
        let valid = |ids: &[u32]| check_head_selection(HeadKind::Hybrid, Some(ids), d.vocab + 1, Some(&d));
        ids[15] = d.vocab as u32 - 1;
        assert!(valid(&ids).is_ok());
        ids[15] += 1;
        assert!(valid(&ids).is_err());
    }

    #[test]
    fn validate_draft_rows_before_loading() {
        let ids = (0..16).collect::<Vec<u32>>();
        assert!(parse_vocab("1 invalid").is_err());
        assert!(crate::qwen4::draft::validate_vocab(248321, 248320).is_err());
        assert!(crate::qwen4::draft::validate_vocab(248320, 248320).is_ok());
        assert!(check_head_vocab(HeadKind::Hybrid, false, Some(&[0]), 17, false).is_ok());
        assert!(check_head_vocab(HeadKind::Hybrid, false, Some(&[]), 17, false).is_err());
        assert!(check_head_vocab(HeadKind::Dense, true, Some(&[0]), 17, false).is_ok());
        assert_eq!(parse_vocab("2 1 2").unwrap(), [1, 2]);
        let err = check_head_vocab(HeadKind::Hybrid, false, None, 17, true).unwrap_err().to_string();
        assert!(err.contains("astral build-draft-vocab") && err.contains("ASTRAL_Q4_HEAD=nvfp4"), "{err}");
        assert!(check_head_vocab(HeadKind::Hybrid, false, Some(&ids), 16, true).is_err());
        assert!(check_head_vocab(HeadKind::Dense, false, Some(&ids[..15]), 17, true).is_err());
        assert!(check_head_vocab(HeadKind::Dense, false, Some(&ids), 15, true).is_err());
        assert!(check_head_vocab(HeadKind::Dense, true, Some(&ids), 17, true).is_err());
        assert!(check_head_vocab(HeadKind::Dense, true, None, 17, true).is_ok());
        for head in [HeadKind::Hybrid, HeadKind::Nvfp4, HeadKind::Dense] {
            assert!(check_head_vocab(head, false, Some(&ids), 17, true).is_ok());
        }
    }
}
