// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `astral-quant`: GGML tensor types and CPU reference dequantisation (spec 03 §3).
//!
//! The reference decoders are written from the GGML block-format definitions
//! (llama.cpp/ggml `ggml-common.h`, `ggml-quants.c`, `ggml-impl.h`; MIT License,
//! Copyright (c) 2023-2026 The ggml authors) and must agree bit-for-bit with them:
//! every GPU kernel for these formats is tested against the functions here.

#![forbid(unsafe_code)]

use astral_core::{AstralError, Result};

pub mod iq;
#[rustfmt::skip]
mod iq_tables;

/// GGML tensor element types, by their on-disk `ggml_type` id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Nvfp4,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> Self {
        use GgmlType::*;
        match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            16 => Iq2Xxs,
            17 => Iq2Xs,
            18 => Iq3Xxs,
            19 => Iq1S,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            23 => Iq4Xs,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            29 => Iq1M,
            30 => Bf16,
            34 => Tq1_0,
            35 => Tq2_0,
            39 => Mxfp4,
            40 => Nvfp4,
            other => Unknown(other),
        }
    }

    pub fn name(self) -> String {
        use GgmlType::*;
        match self {
            F32 => "f32",
            F16 => "f16",
            Q4_0 => "q4_0",
            Q4_1 => "q4_1",
            Q5_0 => "q5_0",
            Q5_1 => "q5_1",
            Q8_0 => "q8_0",
            Q8_1 => "q8_1",
            Q2K => "q2_K",
            Q3K => "q3_K",
            Q4K => "q4_K",
            Q5K => "q5_K",
            Q6K => "q6_K",
            Q8K => "q8_K",
            Iq2Xxs => "iq2_xxs",
            Iq2Xs => "iq2_xs",
            Iq3Xxs => "iq3_xxs",
            Iq1S => "iq1_s",
            Iq4Nl => "iq4_nl",
            Iq3S => "iq3_s",
            Iq2S => "iq2_s",
            Iq4Xs => "iq4_xs",
            I8 => "i8",
            I16 => "i16",
            I32 => "i32",
            I64 => "i64",
            F64 => "f64",
            Iq1M => "iq1_m",
            Bf16 => "bf16",
            Tq1_0 => "tq1_0",
            Tq2_0 => "tq2_0",
            Mxfp4 => "mxfp4",
            Nvfp4 => "nvfp4",
            Unknown(id) => return format!("unknown({id})"),
        }
        .to_string()
    }

    /// (elements per block, bytes per block). `None` for types whose layout Astral
    /// does not know; the loader rejects tensors of those types.
    pub fn layout(self) -> Option<(usize, usize)> {
        use GgmlType::*;
        Some(match self {
            F32 | I32 => (1, 4),
            F16 | Bf16 | I16 => (1, 2),
            I8 => (1, 1),
            I64 | F64 => (1, 8),
            Q4_0 => (32, 18),
            Q4_1 => (32, 20),
            Q5_0 => (32, 22),
            Q5_1 => (32, 24),
            Q8_0 => (32, 34),
            Q8_1 => (32, 36),
            Iq4Nl => (32, 18),
            Mxfp4 => (32, 17),
            Nvfp4 => (64, 36),
            Q2K => (256, 84),
            Q3K => (256, 110),
            Q4K => (256, 144),
            Q5K => (256, 176),
            Q6K => (256, 210),
            Q8K => (256, 292),
            Iq4Xs => (256, 136),
            Iq2Xxs => (256, 66),
            Iq2Xs => (256, 74),
            Iq2S => (256, 82),
            Iq3Xxs => (256, 98),
            Iq3S => (256, 110),
            Iq1M => (256, 56),
            _ => return None,
        })
    }

    /// Whether [`dequantize`] supports this type.
    pub fn can_dequantize(self) -> bool {
        use GgmlType::*;
        matches!(self, F32 | F16 | Bf16 | Q8_0 | Nvfp4 | Mxfp4 | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S | Iq1M)
    }
}

/// IEEE 754 half precision to f32 (exact, including subnormals, inf and NaN).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: value = m * 2^-24. With p = index of m's top bit,
            // value = 2^(p-24) * (1 + rest), so the f32 exponent is p - 24 + 127.
            let p = 31 - m.leading_zeros();
            sign | ((p + 127 - 24) << 23) | ((m << (23 - p)) & 0x7f_ffff)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, m) => sign | 0x7fc0_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// f32 to IEEE half, round-to-nearest-even (matches CUDA `__float2half_rn`), with
/// overflow to infinity, subnormals, and NaN preserved as a quiet NaN.
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | if man == 0 { 0x7c00 } else { 0x7e00 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal (or zero) in half: shift the full significand into place, then round.
        if e < -10 {
            return sign;
        }
        let full = man | 0x80_0000;
        let shift = (14 - e) as u32; // bits dropped
        let mut h = full >> shift;
        let rem = full & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1; // may carry into the exponent, which is the correct rounding (incl. to inf)
    }
    sign | h as u16
}

/// Rounds an f32 to the nearest f16 value and back (what a kernel sees after `__float2half_rn`).
pub fn round_through_f16(f: f32) -> f32 {
    f16_to_f32(f32_to_f16(f))
}

/// bfloat16 to f32 (exact).
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// E2M1 values stored doubled, as integers, exactly as ggml's `kvalues_fp4`.
pub const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// NVFP4 sub-block scale, decoded exactly as ggml's `ggml_ue4m3_to_fp32`:
/// unsigned E4M3 (bias 7, 3 mantissa bits, sign bit ignored), `0x00` and `0x7F`
/// decode to zero, and the result is halved to pair with the doubled [`KVALUES_FP4`].
pub fn ue4m3_scale_ggml(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xf) as i32;
    let man = (x & 0x7) as f32;
    let raw = if exp == 0 { man * 2f32.powi(-9) } else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) };
    raw * 0.5
}

/// MXFP4 block scale: E8M0, halved to pair with the doubled table (ggml `GGML_E8M0_TO_FP32_HALF`).
pub fn e8m0_scale_half(e: u8) -> f32 {
    // 2^(e - 127) / 2 = 2^(e - 128); e = 0 gives 2^-128 (subnormal), computed exactly.
    let exp = e as i32 - 128;
    if exp >= -126 {
        f32::from_bits(((exp + 127) as u32) << 23)
    } else {
        f32::from_bits(1u32 << (exp + 149))
    }
}

/// Q8_0: `{ f16 d; i8 qs[32] }` -> `qs[j] * d`.
pub fn dequant_q8_0(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for j in 0..32 {
        out[j] = (block[2 + j] as i8) as f32 * d;
    }
}

/// NVFP4 (64 elements): `{ u8 d[4]; u8 qs[32] }`. Four 16-element sub-blocks, each with
/// its own UE4M3 scale. In sub-block `s`, byte `qs[s*8 + j]` holds element `s*16 + j`
/// in its low nibble and element `s*16 + j + 8` in its high nibble.
pub fn dequant_nvfp4(block: &[u8], out: &mut [f32]) {
    for s in 0..4 {
        let d = ue4m3_scale_ggml(block[s]);
        for j in 0..8 {
            let q = block[4 + s * 8 + j];
            out[s * 16 + j] = KVALUES_FP4[(q & 0x0f) as usize] as f32 * d;
            out[s * 16 + j + 8] = KVALUES_FP4[(q >> 4) as usize] as f32 * d;
        }
    }
}

/// MXFP4 (32 elements): `{ u8 e; u8 qs[16] }`; low nibble -> `j`, high nibble -> `j + 16`.
pub fn dequant_mxfp4(block: &[u8], out: &mut [f32]) {
    let d = e8m0_scale_half(block[0]);
    for j in 0..16 {
        let q = block[1 + j];
        out[j] = KVALUES_FP4[(q & 0x0f) as usize] as f32 * d;
        out[j + 16] = KVALUES_FP4[(q >> 4) as usize] as f32 * d;
    }
}

/// Repacks GGUF MXFP4 blocks (`{ e; qs[16] }`, 17 bytes, interleaved) into Astral's kernel
/// layout: a 16-byte-aligned value plane (`qs`, 16 bytes per block, same nibble order) and a
/// separate E8M0 scale plane (`es`, 1 byte per block). Load-time data movement only.
pub fn repack_mxfp4(blocks: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    if !blocks.len().is_multiple_of(17) {
        return Err(AstralError::Invalid(format!("mxfp4: {} bytes is not a whole number of 17-byte blocks", blocks.len())));
    }
    let n = blocks.len() / 17;
    let mut qs = Vec::with_capacity(n * 16);
    let mut es = Vec::with_capacity(n);
    for b in blocks.as_chunks::<17>().0 {
        if b[0] > 240 {
            // Scales of 2^114 and above: never produced by real quantizers, and beyond what
            // the GPU kernels decode exactly (they fold a 2^14 factor into the scale).
            return Err(AstralError::Unsupported(format!("mxfp4: block scale exponent {} > 240", b[0])));
        }
        es.push(b[0]);
        qs.extend_from_slice(&b[1..]);
    }
    Ok((qs, es))
}

/// Repacks GGUF Q8_0 blocks (`{ f16 d; i8 qs[32] }`, 34 bytes) into a 16-byte-aligned value
/// plane (32 bytes per block) and an f16 scale plane (2 bytes per block).
pub fn repack_q8_0(blocks: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    if !blocks.len().is_multiple_of(34) {
        return Err(AstralError::Invalid(format!("q8_0: {} bytes is not a whole number of 34-byte blocks", blocks.len())));
    }
    let n = blocks.len() / 34;
    let (mut qs, mut d) = (Vec::with_capacity(n * 32), Vec::with_capacity(n * 2));
    for b in blocks.as_chunks::<34>().0 {
        d.extend_from_slice(&b[..2]);
        qs.extend_from_slice(&b[2..]);
    }
    Ok((qs, d))
}

/// Repacks GGUF NVFP4 blocks (`{ u8 d[4]; u8 qs[32] }`, 36 bytes per 64 elements) into a
/// 16-byte-aligned value plane (32 bytes per block, same nibble order) and a scale plane
/// (4 UE4M3 bytes per block, one per 16-element sub-block).
pub fn repack_nvfp4(blocks: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    if !blocks.len().is_multiple_of(36) {
        return Err(AstralError::Invalid(format!("nvfp4: {} bytes is not a whole number of 36-byte blocks", blocks.len())));
    }
    let n = blocks.len() / 36;
    let (mut qs, mut d) = (Vec::with_capacity(n * 32), Vec::with_capacity(n * 4));
    for b in blocks.as_chunks::<36>().0 {
        // Canonical scales: ggml ignores bit 7 and decodes 0x7F as zero; store exactly that,
        // so a kernel may decode a scale as the f16 with bits `x << 7` (= value * 2^-8).
        d.extend(b[..4].iter().map(|&x| match x & 0x7f {
            0x7f => 0,
            v => v,
        }));
        qs.extend_from_slice(&b[4..]);
    }
    Ok((qs, d))
}

/// Tensor-core weight layout for MXFP4 (`mma.sync.m16n8k16`, A operand = weights).
///
/// The `n x k` matrix (`n % 16 == 0`, `k % 64 == 0`) is cut into tiles of 16 rows x 64
/// columns (two 32-element MXFP4 blocks). Each tile is 512 value bytes plus 32 scale bytes,
/// tiles ordered row-tile major. In a tile, lane `L = 4g + t` of a warp owns 16 contiguous
/// bytes: four words `[row g / block 0, row g+8 / block 0, row g / block 1, row g+8 / block 1]`,
/// each holding bytes `(2t, 2t+1, 2t+8, 2t+9)` of that row's 16-byte block. Low nibbles give
/// the A fragment for the block's columns 0..15, high nibbles for 16..31. Scales: byte
/// `4g + {0,1,2,3}` = E8M0 of (row g, blk 0), (row g+8, blk 0), (row g, blk 1), (row g+8, blk 1).
/// Input is GGUF MXFP4 blocks, row-major (`k / 32` blocks per row).
pub fn repack_mxfp4_mma(blocks: &[u8], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if !n.is_multiple_of(16) || !k.is_multiple_of(64) || blocks.len() != n * k / 32 * 17 {
        return Err(AstralError::Invalid(format!("mxfp4 mma repack: need n % 16 == 0, k % 64 == 0 and {} bytes (got n {n}, k {k}, {} bytes)", n * k / 32 * 17, blocks.len())));
    }
    let bpr = k / 32; // blocks per row
    let blk = |r: usize, b: usize| &blocks[(r * bpr + b) * 17..(r * bpr + b + 1) * 17];
    let (tiles_r, tiles_k) = (n / 16, k / 64);
    let mut q = vec![0u8; tiles_r * tiles_k * 512];
    let mut sc = vec![0u8; tiles_r * tiles_k * 32];
    for tr in 0..tiles_r {
        for tk in 0..tiles_k {
            let tile = tr * tiles_k + tk;
            for g in 0..8 {
                for (slot, (dr, db)) in [(0usize, 0usize), (8, 0), (0, 1), (8, 1)].iter().enumerate() {
                    let b = blk(tr * 16 + g + dr, tk * 2 + db);
                    if b[0] > 240 {
                        return Err(AstralError::Unsupported(format!("mxfp4: block scale exponent {} > 240", b[0])));
                    }
                    sc[tile * 32 + g * 4 + slot] = b[0];
                    for t in 0..4 {
                        let lane = g * 4 + t;
                        let dst = tile * 512 + lane * 16 + slot * 4;
                        let qs = &b[1..];
                        q[dst..dst + 4].copy_from_slice(&[qs[2 * t], qs[2 * t + 1], qs[2 * t + 8], qs[2 * t + 9]]);
                    }
                }
            }
        }
    }
    Ok((q, sc))
}

/// Q4-17Q H1: every N-byte block of `bytes` through an IQ decoder (sizes checked by [`dequantize`]).
fn iq_blocks<const N: usize>(bytes: &[u8], out: &mut [f32], f: fn(&[u8; N], &mut [f32; iq::QK_K])) {
    for (o, b) in out.as_chunks_mut::<{ iq::QK_K }>().0.iter_mut().zip(bytes.as_chunks::<N>().0) {
        f(b, o);
    }
}

/// Dequantises `n` elements of type `ty` from `bytes` (which must hold exactly that many).
pub fn dequantize(ty: GgmlType, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let (blk, sz) = ty.layout().ok_or_else(|| AstralError::Unsupported(format!("layout of {}", ty.name())))?;
    if !n.is_multiple_of(blk) || bytes.len() != n / blk * sz {
        return Err(AstralError::Invalid(format!("{}: {} bytes do not hold {n} elements", ty.name(), bytes.len())));
    }
    let mut out = vec![0f32; n];
    match ty {
        GgmlType::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = f16_to_f32(u16::from_le_bytes(*c));
            }
        }
        GgmlType::Bf16 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = bf16_to_f32(u16::from_le_bytes(*c));
            }
        }
        GgmlType::Q8_0 => {
            for (o, b) in out.as_chunks_mut::<32>().0.iter_mut().zip(bytes.as_chunks::<34>().0) {
                dequant_q8_0(b, o);
            }
        }
        GgmlType::Nvfp4 => {
            for (o, b) in out.as_chunks_mut::<64>().0.iter_mut().zip(bytes.as_chunks::<36>().0) {
                dequant_nvfp4(b, o);
            }
        }
        GgmlType::Mxfp4 => {
            for (o, b) in out.as_chunks_mut::<32>().0.iter_mut().zip(bytes.as_chunks::<17>().0) {
                dequant_mxfp4(b, o);
            }
        }
        GgmlType::Iq2Xxs => iq_blocks(bytes, &mut out, iq::dequant_iq2_xxs),
        GgmlType::Iq2Xs => iq_blocks(bytes, &mut out, iq::dequant_iq2_xs),
        GgmlType::Iq2S => iq_blocks(bytes, &mut out, iq::dequant_iq2_s),
        GgmlType::Iq3Xxs => iq_blocks(bytes, &mut out, iq::dequant_iq3_xxs),
        GgmlType::Iq3S => iq_blocks(bytes, &mut out, iq::dequant_iq3_s),
        GgmlType::Iq1M => iq_blocks(bytes, &mut out, iq::dequant_iq1_m),
        other => return Err(AstralError::Unsupported(format!("dequantize {}", other.name()))),
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2f32.powi(-24)); // largest subnormal
        assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14)); // smallest normal
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000); // -0
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn f16_exhaustive_against_formula() {
        // All 65,536 bit patterns against the IEEE definition evaluated in f64.
        for h in 0u32..=0xffff {
            let h = h as u16;
            let (s, e, m) = ((h >> 15) as i32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f64);
            let got = f16_to_f32(h);
            let sign = if s == 1 { -1.0 } else { 1.0 };
            match e {
                0x1f if m == 0.0 => assert!(got.is_infinite() && (got < 0.0) == (s == 1), "{h:#06x}"),
                0x1f => assert!(got.is_nan(), "{h:#06x}"),
                0 => assert_eq!(got as f64, sign * m * 2f64.powi(-24), "{h:#06x}"),
                _ => assert_eq!(got as f64, sign * (1.0 + m / 1024.0) * 2f64.powi(e - 15), "{h:#06x}"),
            }
        }
    }

    #[test]
    fn bf16_known_values() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc040), -3.0);
    }

    #[test]
    fn ue4m3_matches_ggml_definition() {
        assert_eq!(ue4m3_scale_ggml(0x00), 0.0);
        assert_eq!(ue4m3_scale_ggml(0x7f), 0.0);
        assert_eq!(ue4m3_scale_ggml(0x38), 0.5); // exp 7, man 0: raw 1.0, halved
        assert_eq!(ue4m3_scale_ggml(0x01), 2f32.powi(-9) * 0.5); // subnormal
        assert_eq!(ue4m3_scale_ggml(0x7e), 224.0); // raw 448, halved
        assert_eq!(ue4m3_scale_ggml(0xb8), ue4m3_scale_ggml(0x38), "sign bit ignored");
        // Monotonic over the valid range.
        let mut prev = 0.0;
        for x in 1u8..0x7f {
            let v = ue4m3_scale_ggml(x);
            assert!(v > prev, "{x:#04x}");
            prev = v;
        }
    }

    #[test]
    fn nvfp4_nibble_order_and_scales() {
        // Sub-block scales 1.0, 2.0, 0.5, 4.0 (true values; ggml stores them halved).
        let mut b = [0u8; 36];
        b[0] = 0x38; // raw 1.0
        b[1] = 0x40; // raw 2.0
        b[2] = 0x30; // raw 0.5
        b[3] = 0x48; // raw 4.0
        for s in 0..4 {
            for j in 0..8 {
                // low nibble = index (j % 8) -> E2M1 {0,0.5,1,1.5,2,3,4,6}; high nibble = negative 6.0
                b[4 + s * 8 + j] = (j as u8) | (0xf << 4);
            }
        }
        let mut out = [0f32; 64];
        dequant_nvfp4(&b, &mut out);
        let e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let scales = [1.0, 2.0, 0.5, 4.0];
        for s in 0..4 {
            for j in 0..8 {
                assert_eq!(out[s * 16 + j], e2m1[j] * scales[s], "low s{s} j{j}");
                assert_eq!(out[s * 16 + j + 8], -6.0 * scales[s], "high s{s} j{j}");
            }
        }
    }

    #[test]
    fn q8_0_block() {
        let mut b = [0u8; 34];
        b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        for j in 0..32 {
            b[2 + j] = (j as i8 - 16) as u8;
        }
        let mut out = [0f32; 32];
        dequant_q8_0(&b, &mut out);
        for j in 0..32 {
            assert_eq!(out[j], (j as f32 - 16.0) * 0.5);
        }
    }

    #[test]
    fn mxfp4_block() {
        let mut b = [0u8; 17];
        b[0] = 127; // 2^0, halved -> 0.5 pairs with doubled table
        for j in 0..16 {
            b[1 + j] = 0x7 | (0x9 << 4); // +6.0 low, -0.5 high
        }
        let mut out = [0f32; 32];
        dequant_mxfp4(&b, &mut out);
        assert!(out[..16].iter().all(|&v| v == 6.0));
        assert!(out[16..].iter().all(|&v| v == -0.5));
        // 2^-128 is subnormal: build it from bits (powi may flush it to zero).
        assert_eq!(e8m0_scale_half(0), f32::from_bits(1 << 21));
        assert_eq!(e8m0_scale_half(254), 2f32.powi(126));
    }

    #[test]
    fn dequantize_checks_sizes() {
        assert!(dequantize(GgmlType::Q8_0, &[0u8; 34], 32).is_ok());
        assert!(dequantize(GgmlType::Q8_0, &[0u8; 33], 32).is_err());
        assert!(dequantize(GgmlType::Nvfp4, &[0u8; 36], 32).is_err(), "NVFP4 blocks are 64 elements");
        assert!(dequantize(GgmlType::Q4K, &[0u8; 144], 256).is_err(), "unsupported types error, not garbage");
    }

    #[test]
    fn repack_mxfp4_splits_planes() {
        let mut blocks = vec![0u8; 34];
        blocks[0] = 127;
        blocks[1..17].iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
        blocks[17] = 130;
        blocks[18..34].iter_mut().for_each(|b| *b = 0xab);
        let (qs, es) = repack_mxfp4(&blocks).unwrap();
        assert_eq!(es, vec![127, 130]);
        assert_eq!(&qs[..16], &(0u8..16).collect::<Vec<_>>()[..]);
        assert!(qs[16..].iter().all(|&b| b == 0xab));
        assert!(repack_mxfp4(&blocks[..20]).is_err());
    }

    #[test]
    fn f32_to_f16_round_trips_every_half_and_rounds_to_even() {
        for h in 0u32..=0xffff {
            let h = h as u16;
            let f = f16_to_f32(h);
            if f.is_nan() {
                assert!(f16_to_f32(f32_to_f16(f)).is_nan());
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "{h:#06x}");
        }
        // Ties to even: 1 + 2^-11 is halfway between 1.0 (0x3c00) and the next half (0x3c01).
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
        assert_eq!(f32_to_f16(65520.0), 0x7c00, "rounds up to inf");
        assert_eq!(f32_to_f16(65519.0), 0x7bff);
        assert_eq!(f32_to_f16(2f32.powi(-25)), 0x0000, "tie to even at the smallest subnormal");
        assert_eq!(f32_to_f16(1.5 * 2f32.powi(-24)), 0x0002);
    }

    #[test]
    fn mma_repack_places_every_nibble_and_scale() {
        // Give every block a unique scale and every byte a unique pattern, then check the
        // documented lane mapping for every element.
        let (n, k) = (32usize, 128usize);
        let bpr = k / 32;
        let mut blocks = vec![0u8; n * bpr * 17];
        for r in 0..n {
            for b in 0..bpr {
                let o = (r * bpr + b) * 17;
                blocks[o] = (100 + (r * bpr + b) % 100) as u8;
                for j in 0..16 {
                    blocks[o + 1 + j] = ((r * 7 + b * 13 + j * 31) % 256) as u8;
                }
            }
        }
        let (q, sc) = repack_mxfp4_mma(&blocks, n, k).unwrap();
        let tiles_k = k / 64;
        for r in 0..n {
            for c in 0..k {
                let (b, e) = (c / 32, c % 32);
                let byte = blocks[(r * bpr + b) * 17 + 1 + (e % 16)];
                let want = if e < 16 { byte & 0xf } else { byte >> 4 };
                // Locate through the layout.
                let (tr, tk) = (r / 16, c / 64);
                let (g, dr) = ((r % 16) % 8, (r % 16) / 8);
                let db = (c % 64) / 32;
                let col = e % 16; // column within the 16-wide mma k-tile
                let t = (col % 8) / 2;
                let pos = (col % 2) + if col >= 8 { 2 } else { 0 };
                let slot = dr + 2 * db;
                let got_byte = q[(tr * tiles_k + tk) * 512 + (g * 4 + t) * 16 + slot * 4 + pos];
                let got = if e < 16 { got_byte & 0xf } else { got_byte >> 4 };
                assert_eq!(got, want, "r{r} c{c}");
                assert_eq!(sc[(tr * tiles_k + tk) * 32 + g * 4 + slot], blocks[(r * bpr + b) * 17], "scale r{r} c{c}");
            }
        }
        assert!(repack_mxfp4_mma(&blocks, 24, k).is_err());
    }

    #[test]
    fn repack_q8_0_and_nvfp4_split_planes() {
        let mut q8 = vec![0u8; 68];
        q8[0..2].copy_from_slice(&[0x00, 0x3c]);
        q8[2..34].iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
        q8[34..36].copy_from_slice(&[0x11, 0x22]);
        let (qs, d) = repack_q8_0(&q8).unwrap();
        assert_eq!(d, vec![0x00, 0x3c, 0x11, 0x22]);
        assert_eq!(&qs[..32], &(0u8..32).collect::<Vec<_>>()[..]);
        let mut nv = vec![0u8; 72];
        nv[0..4].copy_from_slice(&[1, 2, 3, 4]);
        nv[36..40].copy_from_slice(&[5, 6, 7, 8]);
        nv[40] = 0xee;
        let (qs, d) = repack_nvfp4(&nv).unwrap();
        assert_eq!(d, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!((qs.len(), qs[32]), (64, 0xee));
        assert!(repack_q8_0(&q8[..40]).is_err() && repack_nvfp4(&nv[..40]).is_err());
    }

    #[test]
    fn type_ids_round_trip_names() {
        assert_eq!(GgmlType::from_id(40), GgmlType::Nvfp4);
        assert_eq!(GgmlType::from_id(8).name(), "q8_0");
        assert_eq!(GgmlType::from_id(999), GgmlType::Unknown(999));
        assert_eq!(GgmlType::Nvfp4.layout(), Some((64, 36)));
    }
}

/// UE4M3 byte for 2^p, p in -9..=8 (subnormals below 2^-6). ggml decodes it with a 0.5
/// factor against doubled E2M1 values, so the decoded weight is exactly e2m1 * 2^p.
fn ue4m3_pow2(p: i32) -> u8 {
    match p {
        -9 => 1,
        -8 => 2,
        -7 => 4,
        -6..=8 => ((p + 7) as u8) << 3,
        _ => unreachable!("p {p} outside the UE4M3 power-of-two range"),
    }
}

/// E2M1 code nearest to `v` (round to nearest, ties to the even code).
fn e2m1_encode(v: f32) -> u8 {
    const VALS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let a = v.abs();
    let mut best = 0usize;
    for (i, &val) in VALS.iter().enumerate().skip(1) {
        let (d, db) = ((a - val).abs(), (a - VALS[best]).abs());
        if d < db || (d == db && i % 2 == 0) {
            best = i;
        }
    }
    (best as u8) | if v < 0.0 && best != 0 { 8 } else { 0 }
}

/// Result of [`mxfp4_ct_to_nvfp4`].
pub struct Mxfp4AsNvfp4 {
    /// NVFP4 value plane (`repack_nvfp4` layout: K/2 bytes per row, 8 bytes per 16 values,
    /// low nibble = value j, high = value j + 8).
    pub qs: Vec<u8>,
    /// UE4M3 scale per 16 values (K/16 bytes per row).
    pub aux: Vec<u8>,
    /// Per-matrix factor the kernels apply to every output (2^offset).
    pub mat_scale: f32,
    /// Blocks whose exponent was below the 18-binade UE4M3 window and were re-encoded.
    pub reencoded_blocks: usize,
}

/// Converts a compressed-tensors `mxfp4-pack-quantized` matrix (`packed` [n][k/2], value 2i in
/// the low nibble; `scales` [n][k/32] E8M0) to the NVFP4 layout of [`repack_nvfp4`].
///
/// Lossless when every block exponent is within 17 of the matrix maximum: an MXFP4 block is two
/// NVFP4 sub-blocks with the power-of-two scale 2^(e - emax + 8) (exact in UE4M3), and
/// `mat_scale = 2^(emax - 127 - 8)` restores the magnitude. Blocks below that window (rare) are
/// re-encoded at the smallest scale, rounding each value to the nearest E2M1 code.
pub fn mxfp4_ct_to_nvfp4(packed: &[u8], scales: &[u8], n: usize, k: usize) -> Result<Mxfp4AsNvfp4> {
    if !k.is_multiple_of(64) || packed.len() != n * k / 2 || scales.len() != n * k / 32 {
        return Err(AstralError::Invalid(format!("mxfp4 ct: n {n} k {k}: {} packed / {} scale bytes", packed.len(), scales.len())));
    }
    if scales.contains(&0xff) {
        return Err(AstralError::Invalid("mxfp4 ct: NaN (0xFF) block scale".into()));
    }
    let emax = *scales.iter().max().unwrap_or(&127) as i32;
    let mut qs = vec![0u8; n * k / 2];
    let mut aux = vec![0u8; n * k / 16];
    let mut reencoded = 0usize;
    let mut vals = [0u8; 32];
    for r in 0..n {
        for b in 0..k / 32 {
            let src = &packed[r * k / 2 + b * 16..r * k / 2 + b * 16 + 16];
            for (i, &byte) in src.iter().enumerate() {
                vals[2 * i] = byte & 0x0f;
                vals[2 * i + 1] = byte >> 4;
            }
            let mut p = scales[r * k / 32 + b] as i32 - emax + 8;
            if p < -9 {
                // Re-encode at 2^-9: each value shrinks by 2^(p + 9) (< 1).
                let f = 2f32.powi(p + 9);
                for v in vals.iter_mut() {
                    *v = e2m1_encode(e2m1_value(*v) * f);
                }
                p = -9;
                reencoded += 1;
            }
            let sc = ue4m3_pow2(p);
            for sb in 0..2 {
                let o = r * k / 2 + b * 16 + sb * 8;
                for j in 0..8 {
                    qs[o + j] = vals[sb * 16 + j] | (vals[sb * 16 + j + 8] << 4);
                }
                aux[r * k / 16 + b * 2 + sb] = sc;
            }
        }
    }
    Ok(Mxfp4AsNvfp4 { qs, aux, mat_scale: 2f32.powi(emax - 127 - 8), reencoded_blocks: reencoded })
}

/// The value of an E2M1 code.
pub fn e2m1_value(c: u8) -> f32 {
    const VALS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = VALS[(c & 7) as usize];
    if c & 8 != 0 {
        -v
    } else {
        v
    }
}

#[cfg(test)]
mod mxfp4_ct_tests {
    use super::*;

    #[test]
    fn mxfp4_ct_matches_nvfp4_decode() {
        // 2 rows x 64 values; exponents spanning the window, one below it.
        let (n, k) = (2usize, 64usize);
        let mut packed = vec![0u8; n * k / 2];
        for (i, b) in packed.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37) ^ 0x5a;
        }
        let scales = vec![120u8, 110, 127, 115];
        let c = mxfp4_ct_to_nvfp4(&packed, &scales, n, k).unwrap();
        assert_eq!(c.reencoded_blocks, 0);
        // Rebuild ggml NVFP4 blocks (4 x UE4M3 + 32 bytes per 64 values) and decode them.
        let mut blocks = Vec::new();
        for r in 0..n {
            blocks.extend_from_slice(&c.aux[r * 4..r * 4 + 4]);
            blocks.extend_from_slice(&c.qs[r * 32..r * 32 + 32]);
        }
        let mut got = vec![0f32; n * k];
        for (bi, blk) in blocks.as_chunks::<36>().0.iter().enumerate() {
            dequant_nvfp4(blk, &mut got[bi * 64..bi * 64 + 64]);
        }
        for r in 0..n {
            for j in 0..k {
                let byte = packed[r * k / 2 + j / 2];
                let code = if j % 2 == 0 { byte & 0xf } else { byte >> 4 };
                let want = e2m1_value(code) * 2f32.powi(scales[r * 2 + j / 32] as i32 - 127);
                assert_eq!(got[r * k + j] * c.mat_scale, want, "row {r} value {j}");
            }
        }
    }
}

/// Tensor-core fragment layout of an NVFP4 matrix stack (`repack_nvfp4` planes: `qs`
/// [mats][n][k/2], `aux` [mats][n][k/16]) for the prefill GEMM (`astral_gemm_nvfp4_mma5`).
///
/// Tiles of 16 rows x 64 columns. In a tile, lane `L` (g = L / 4, t = L % 4) of a warp owns 16
/// bytes: one 32-bit word per 16-column step `ks`, holding the 8 E2M1 codes of its
/// `mma.m16n8k16` A fragment — pairs (row g, cols 2t, 2t+1), (row g+8, same), (row g,
/// cols 2t+8, 2t+9), (row g+8, same) — with pair p's two codes at bits 12-4p and 28-4p, so
/// `w << 4p` puts them where `(w & 0x80008000) | ((w >> 3) & 0x0E000E00)` turns them into an
/// f16 pair (value * 2^-14). Tiles are ordered [mat][row tile][column tile]; scales likewise,
/// 64 bytes per tile: byte `8g + 2ks + h` = UE4M3 of (row g + 8h, sub-block ks).
pub fn nvfp4_frag_layout(qs: &[u8], aux: &[u8], n: usize, k: usize, mats: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if !n.is_multiple_of(16) || !k.is_multiple_of(64) || qs.len() != mats * n * k / 2 || aux.len() != mats * n * k / 16 {
        return Err(AstralError::Invalid(format!("nvfp4 frag layout: n {n} k {k} x{mats}: {} / {} bytes", qs.len(), aux.len())));
    }
    let (nt, kc_n) = (n / 16, k / 64);
    let mut frag = vec![0u8; mats * n * k / 2];
    let mut fs = vec![0u8; mats * n * k / 16];
    for e in 0..mats {
        let q = &qs[e * n * k / 2..(e + 1) * n * k / 2];
        let a = &aux[e * n * k / 16..(e + 1) * n * k / 16];
        let nib = |row: usize, col: usize| -> u32 {
            let sb = col / 16;
            let j = col % 16;
            let byte = q[row * (k / 2) + sb * 8 + (j % 8)];
            (if j < 8 { byte & 0x0f } else { byte >> 4 }) as u32
        };
        for rt in 0..nt {
            for kc in 0..kc_n {
                let tile = (e * nt + rt) * kc_n + kc;
                for lane in 0..32 {
                    let (g, t) = (lane / 4, lane % 4);
                    for ks in 0..4 {
                        let c0 = kc * 64 + ks * 16 + 2 * t;
                        let r = rt * 16 + g;
                        let pairs = [(r, c0), (r + 8, c0), (r, c0 + 8), (r + 8, c0 + 8)];
                        let mut w = 0u32;
                        for (p, &(row, col)) in pairs.iter().enumerate() {
                            w |= nib(row, col) << (12 - 4 * p);
                            w |= nib(row, col + 1) << (28 - 4 * p);
                        }
                        let o = (tile * 32 + lane) * 16 + ks * 4;
                        frag[o..o + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
                for g in 0..8 {
                    for ks in 0..4 {
                        for h in 0..2 {
                            fs[tile * 64 + g * 8 + ks * 2 + h] = a[(rt * 16 + g + 8 * h) * (k / 16) + kc * 4 + ks];
                        }
                    }
                }
            }
        }
    }
    Ok((frag, fs))
}

/// The values of a compressed-tensors MXFP4 matrix (`packed` [n][k/2], value 2i in the low nibble)
/// reordered to the NVFP4 nibble layout of [`repack_nvfp4`] (16-value sub-blocks, low nibble =
/// value j, high = value j + 8), unchanged otherwise: paired with the original E8M0 scales it is
/// exactly the checkpoint's MXFP4 matrix.
pub fn mxfp4_ct_reorder(packed: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    if !k.is_multiple_of(32) || packed.len() != n * k / 2 {
        return Err(AstralError::Invalid(format!("mxfp4 reorder: n {n} k {k}: {} bytes", packed.len())));
    }
    let mut qs = vec![0u8; n * k / 2];
    for (blk, (src, dst)) in packed.as_chunks::<16>().0.iter().zip(qs.as_chunks_mut::<16>().0).enumerate() {
        let _ = blk;
        let mut vals = [0u8; 32];
        for (i, &b) in src.iter().enumerate() {
            vals[2 * i] = b & 0x0f;
            vals[2 * i + 1] = b >> 4;
        }
        for sb in 0..2 {
            for j in 0..8 {
                dst[sb * 8 + j] = vals[sb * 16 + j] | (vals[sb * 16 + j + 8] << 4);
            }
        }
    }
    Ok(qs)
}

/// The value of an OCP E4M3 (`float8_e4m3fn`) byte: bias 7, no infinities, `S.1111.111` is NaN.
pub fn e4m3fn_value(x: u8) -> f32 {
    let (e, m) = (((x >> 3) & 0xf) as i32, (x & 7) as f32);
    let v = if e == 15 && x & 7 == 7 {
        f32::NAN
    } else if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if x & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// An NVFP4 matrix in the planes of [`repack_nvfp4`] plus its per-matrix factor.
#[derive(Debug, Clone, PartialEq)]
pub struct Nvfp4Planes {
    /// K/2 bytes per row; per 16-value sub-block, low nibble = value j, high = value j + 8.
    pub qs: Vec<u8>,
    /// One UE4M3 scale byte per 16 values (K/16 per row).
    pub aux: Vec<u8>,
    pub mat_scale: f32,
}

/// Converts a ModelOpt NVFP4 matrix (`weight` U8 [n][k/2] with value 2i in the low nibble,
/// `weight_scale` E4M3 [n][k/16], `weight_scale_2` F32) into caller-owned value and scale plane
/// slices (`qs_out` of `n * k / 2` bytes, `aux_out` of `n * k / 16` bytes). Lossless: the E2M1
/// codes only move between nibbles, and a positive E4M3 byte decodes exactly as the UE4M3 byte of
/// [`ue4m3_scale_ggml`] (times the 2 it removes against the doubled table). Refuses invalid
/// dimensions, mismatched output slice lengths, negative or NaN block scales, and a non-finite or
/// non-positive `weight_scale_2` instead of guessing.
pub fn modelopt_nvfp4_to_planes_into(weight: &[u8], weight_scale: &[u8], weight_scale_2: f32, n: usize, k: usize, qs_out: &mut [u8], aux_out: &mut [u8]) -> Result<()> {
    if !k.is_multiple_of(16) || weight.len() != n * k / 2 || weight_scale.len() != n * k / 16 {
        return Err(AstralError::Invalid(format!("modelopt nvfp4: n {n} k {k}: {} weight / {} scale bytes", weight.len(), weight_scale.len())));
    }
    if qs_out.len() != weight.len() || aux_out.len() != weight_scale.len() {
        return Err(AstralError::Invalid(format!("modelopt nvfp4: n {n} k {k}: output buffer {} value / {} scale bytes", qs_out.len(), aux_out.len())));
    }
    if !(weight_scale_2.is_finite() && weight_scale_2 > 0.0) {
        return Err(AstralError::Invalid(format!("modelopt nvfp4: weight_scale_2 {weight_scale_2}")));
    }
    if let Some(i) = weight_scale.iter().position(|&x| x & 0x80 != 0 || x == 0x7f) {
        return Err(AstralError::Invalid(format!("modelopt nvfp4: block scale {i} is 0x{:02x} (negative or NaN)", weight_scale[i])));
    }
    for (src, dst) in weight.as_chunks::<8>().0.iter().zip(qs_out.as_chunks_mut::<8>().0.iter_mut()) {
        dst[0] = (src[0] & 0x0f) | ((src[4] & 0x0f) << 4);
        dst[1] = (src[0] >> 4) | (src[4] & 0xf0);
        dst[2] = (src[1] & 0x0f) | ((src[5] & 0x0f) << 4);
        dst[3] = (src[1] >> 4) | (src[5] & 0xf0);
        dst[4] = (src[2] & 0x0f) | ((src[6] & 0x0f) << 4);
        dst[5] = (src[2] >> 4) | (src[6] & 0xf0);
        dst[6] = (src[3] & 0x0f) | ((src[7] & 0x0f) << 4);
        dst[7] = (src[3] >> 4) | (src[7] & 0xf0);
    }
    aux_out.copy_from_slice(weight_scale);
    Ok(())
}

/// Converts a ModelOpt NVFP4 matrix (`weight` U8 [n][k/2] with value 2i in the low nibble,
/// `weight_scale` E4M3 [n][k/16], `weight_scale_2` F32) to [`Nvfp4Planes`]. Lossless: the E2M1
/// codes only move between nibbles, a positive E4M3 byte decodes exactly as the UE4M3 byte of
/// [`ue4m3_scale_ggml`] (times the 2 it removes against the doubled table), and
/// `weight_scale_2` becomes `mat_scale`. Refuses negative or NaN block scales and a
/// non-finite or non-positive `weight_scale_2` instead of guessing.
pub fn modelopt_nvfp4_to_planes(weight: &[u8], weight_scale: &[u8], weight_scale_2: f32, n: usize, k: usize) -> Result<Nvfp4Planes> {
    let mut qs = vec![0u8; weight.len()];
    let mut aux = vec![0u8; weight_scale.len()];
    modelopt_nvfp4_to_planes_into(weight, weight_scale, weight_scale_2, n, k, &mut qs, &mut aux)?;
    Ok(Nvfp4Planes { qs, aux, mat_scale: weight_scale_2 })
}

/// Stacks matrices with the same `k` and `mat_scale` row-wise (ModelOpt's separate expert
/// `gate_proj` and `up_proj` into one `gate_up` matrix). Different factors cannot share one
/// `mat_scale` without re-rounding, so they are refused with both values.
pub fn stack_nvfp4_rows(parts: &[&Nvfp4Planes]) -> Result<Nvfp4Planes> {
    let first = parts.first().ok_or_else(|| AstralError::Invalid("stack nvfp4: no matrices".into()))?;
    if let Some(p) = parts.iter().find(|p| p.mat_scale.to_bits() != first.mat_scale.to_bits()) {
        return Err(AstralError::Invalid(format!("stack nvfp4: mat_scale {} and {} differ", first.mat_scale, p.mat_scale)));
    }
    if parts.iter().any(|p| p.qs.len() * 2 != p.aux.len() * 16) {
        return Err(AstralError::Invalid("stack nvfp4: value and scale planes disagree".into()));
    }
    Ok(Nvfp4Planes { qs: parts.iter().flat_map(|p| p.qs.iter().copied()).collect(), aux: parts.iter().flat_map(|p| p.aux.iter().copied()).collect(), mat_scale: first.mat_scale })
}

/// Compile-time positive, non-NaN OCP E4M3 (`float8_e4m3fn`) value for codes `0x00..0x7f`.
const fn e4m3fn_pos_value(c: u8) -> f32 {
    let e = (c >> 3) & 0xf;
    let m = c & 7;
    if e == 0 {
        (m as f32) / 512.0
    } else {
        f32::from_bits((((120 + e) as u32) << 23) | ((m as u32) << 20))
    }
}

/// Positive, non-NaN OCP E4M3 scale values indexed by code `0..127` (monotonically increasing; `0x7f` is NaN).
const E4M3_POS_SCALES: [f32; 127] = {
    let mut table = [0.0f32; 127];
    let mut i = 0usize;
    while i < 127 {
        table[i] = e4m3fn_pos_value(i as u8);
        i += 1;
    }
    table
};

/// Nearest non-negative E2M1 code (`0..=7`) for magnitude `t >= 0`, rounding exact midpoints to the even code.
#[inline(always)]
fn quantize_e2m1_mag(t: f32) -> u8 {
    u8::from(t > 0.25) + u8::from(t >= 0.75) + u8::from(t > 1.25) + u8::from(t >= 1.75) + u8::from(t > 2.5) + u8::from(t >= 3.5) + u8::from(t > 5.0)
}

/// Quantises one 16-value block into its positive E4M3 scale code and 16 E2M1 4-bit codes.
#[inline(always)]
fn quantize_nvfp4_block(blk: &[f32; 16], s2: f32) -> (u8, [u8; 16]) {
    let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
    let want = amax / 6.0 / s2;
    // Nearest E4M3 value (ties to the lower code; the positive codes are in value order); saturates at 448.
    let i = E4M3_POS_SCALES.partition_point(|&val| val < want).min(E4M3_POS_SCALES.len() - 1);
    let code = if i > 0 && (want - E4M3_POS_SCALES[i - 1]) <= (E4M3_POS_SCALES[i] - want) { (i - 1) as u8 } else { i as u8 };
    let d = E4M3_POS_SCALES[code as usize] * s2;
    let mut qs = [0u8; 16];
    if d > 0.0 {
        // Multiplying by a rounded reciprocal can move a midpoint across an E2M1 rounding boundary.
        for (q, &v) in qs.iter_mut().zip(blk.iter()) {
            let lv = quantize_e2m1_mag((v / d).abs());
            *q = if lv != 0 && v < 0.0 { lv | 8 } else { lv };
        }
    }
    (code, qs)
}

fn amax_bf16_bits(chunk: &[u8]) -> u16 {
    chunk.as_chunks::<2>().0.iter().fold(0u16, |m, c| m.max(u16::from_le_bytes(*c) & 0x7fff))
}

fn quantize_bf16_rows(b_rows: &[u8], qs_rows: &mut [u8], aux_rows: &mut [u8], s2: f32) {
    for ((src, dst), aux) in b_rows.as_chunks::<32>().0.iter().zip(qs_rows.as_chunks_mut::<8>().0.iter_mut()).zip(aux_rows.iter_mut()) {
        let mut blk = [0f32; 16];
        for (v, c) in blk.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
            *v = bf16_to_f32(u16::from_le_bytes(*c));
        }
        let (code, qs) = quantize_nvfp4_block(&blk, s2);
        *aux = code;
        for j in 0..8 {
            dst[j] = qs[j] | (qs[j + 8] << 4);
        }
    }
}

/// Q4-13M: quantises an f32 matrix `[n][k]` (k % 16 == 0) the ModelOpt NVFP4 way, given the matrix factor
/// `s2` (`weight_scale_2`; callers pass `amax / (6 * 448)` of every matrix that will share it, as gate and up
/// do): each 16-value block's E4M3 scale is `amax_block / 6 / s2` rounded to the nearest E4M3 value (ties to the
/// lower code; 0 for an all-zero block), and each value is the nearest E2M1 level of `x / (scale * s2)` (ties to
/// the even code; zero is code 0). Returns `weight` (value 2i in the low nibble) and `weight_scale` in the
/// layout [`modelopt_nvfp4_to_planes`] reads, so a quantised matrix loads exactly as a released one. Refuses
/// non-finite values and a non-finite or non-positive `s2`.
pub fn quantize_modelopt_nvfp4(x: &[f32], n: usize, k: usize, s2: f32) -> Result<(Vec<u8>, Vec<u8>)> {
    if !k.is_multiple_of(16) || n.checked_mul(k) != Some(x.len()) {
        return Err(AstralError::Invalid(format!("modelopt nvfp4 quantise: {} values for [{n}][{k}]", x.len())));
    }
    if !(s2.is_finite() && s2 > 0.0) {
        return Err(AstralError::Invalid(format!("modelopt nvfp4 quantise: weight_scale_2 {s2}")));
    }
    if let Some(i) = x.iter().position(|v| !v.is_finite()) {
        return Err(AstralError::Invalid(format!("modelopt nvfp4 quantise: value {i} is {}", x[i])));
    }
    let mut w = vec![0u8; n * k / 2];
    let mut s = vec![0u8; n * k / 16];
    for ((blk, dst), sc) in x.as_chunks::<16>().0.iter().zip(w.as_chunks_mut::<8>().0.iter_mut()).zip(s.iter_mut()) {
        let (code, qs) = quantize_nvfp4_block(blk, s2);
        *sc = code;
        for j in 0..8 {
            dst[j] = qs[2 * j] | (qs[2 * j + 1] << 4);
        }
    }
    Ok((w, s))
}

/// L1 (v3.0.427, `ASTRAL_Q4_HEAD=nvfp4`): a BF16 matrix `[n][k]` (little-endian bytes, k % 16 == 0) quantised the ModelOpt NVFP4
/// way ([`quantize_modelopt_nvfp4`] with the factor [`modelopt_nvfp4_scale2`] of the whole matrix's largest magnitude) into
/// [`Nvfp4Planes`], on `threads` workers over row ranges. The planes do not depend on `threads`.
pub fn quantize_bf16_nvfp4(b: &[u8], n: usize, k: usize, threads: usize) -> Result<Nvfp4Planes> {
    if !k.is_multiple_of(16) || n.checked_mul(k).and_then(|v| v.checked_mul(2)) != Some(b.len()) {
        return Err(AstralError::Invalid(format!("bf16 nvfp4 quantise: {} bytes for [{n}][{k}]", b.len())));
    }
    if n == 0 || k == 0 {
        return Ok(Nvfp4Planes { qs: Vec::new(), aux: Vec::new(), mat_scale: 1.0 });
    }
    let rows = n.div_ceil(threads.clamp(1, 64)).max(1);
    let lost = || AstralError::Invalid("bf16 nvfp4 quantise: a worker panicked".into());
    let max_bits = if rows >= n {
        amax_bf16_bits(b)
    } else {
        std::thread::scope(|s| {
            let hs: Vec<_> = b.chunks(rows * k * 2).map(|chunk| s.spawn(move || amax_bf16_bits(chunk))).collect();
            hs.into_iter().try_fold(0u16, |m, h| h.join().map(|v| m.max(v)).map_err(|_| lost()))
        })?
    };
    let amax = bf16_to_f32(max_bits);
    if !amax.is_finite() {
        return Err(AstralError::Invalid(format!("bf16 nvfp4 quantise: largest magnitude {amax}")));
    }
    let s2 = modelopt_nvfp4_scale2(amax);
    let mut qs = vec![0u8; n * k / 2];
    let mut aux = vec![0u8; n * k / 16];
    if rows >= n {
        quantize_bf16_rows(b, &mut qs, &mut aux, s2);
    } else {
        std::thread::scope(|s| -> Result<()> {
            let hs: Vec<_> = b
                .chunks(rows * k * 2)
                .zip(qs.chunks_mut(rows * k / 2))
                .zip(aux.chunks_mut(rows * k / 16))
                .map(|((b_rows, qs_rows), aux_rows)| s.spawn(move || quantize_bf16_rows(b_rows, qs_rows, aux_rows, s2)))
                .collect();
            for h in hs {
                h.join().map_err(|_| lost())?;
            }
            Ok(())
        })?;
    }
    Ok(Nvfp4Planes { qs, aux, mat_scale: s2 })
}

/// Row-indexed variant of [`quantize_bf16_nvfp4`]: quantises the rows `rows` directly from a BF16 matrix
/// `[total_rows][k]` (little-endian bytes, `k % 16 == 0`) into [`Nvfp4Planes`] across up to `threads` workers,
/// computing `mat_scale` from the selected rows' largest magnitude. Output bytes and `mat_scale` match
/// gathering `rows` and calling [`quantize_bf16_nvfp4`] bit for bit and do not depend on `threads`.
pub fn quantize_bf16_nvfp4_rows(b: &[u8], total_rows: usize, k: usize, rows: &[u32], threads: usize) -> Result<Nvfp4Planes> {
    if !k.is_multiple_of(16) || total_rows.checked_mul(k).and_then(|v| v.checked_mul(2)) != Some(b.len()) {
        return Err(AstralError::Invalid(format!("bf16 nvfp4 quantise: {} bytes for [{total_rows}][{k}]", b.len())));
    }
    if let Some((i, &row)) = rows.iter().enumerate().find(|&(_, &row)| (row as usize) >= total_rows) {
        return Err(AstralError::Invalid(format!("bf16 nvfp4 quantise: row index {row} at position {i} out of bounds for {total_rows} rows")));
    }
    let n = rows.len();
    if n == 0 || k == 0 {
        return Ok(Nvfp4Planes { qs: Vec::new(), aux: Vec::new(), mat_scale: 1.0 });
    }
    let (row_bytes, qs_row, aux_row) = (k * 2, k / 2, k / 16);
    let qs_len = n.checked_mul(qs_row).ok_or_else(|| AstralError::Invalid(format!("bf16 nvfp4 quantise: plane size overflows for [{n}][{k}]")))?;
    let aux_len = n.checked_mul(aux_row).ok_or_else(|| AstralError::Invalid(format!("bf16 nvfp4 quantise: scale plane size overflows for [{n}][{k}]")))?;
    let chunk_rows = n.div_ceil(threads.clamp(1, 64)).max(1);
    let lost = || AstralError::Invalid("bf16 nvfp4 quantise: a worker panicked".into());
    let amax_rows = |row_ids: &[u32]| -> u16 {
        row_ids.iter().fold(0u16, |m, &row| {
            let off = (row as usize) * row_bytes;
            m.max(amax_bf16_bits(&b[off..off + row_bytes]))
        })
    };
    let max_bits = if chunk_rows >= n {
        amax_rows(rows)
    } else {
        std::thread::scope(|s| {
            let hs: Vec<_> = rows.chunks(chunk_rows).map(|chunk| s.spawn(move || amax_rows(chunk))).collect();
            hs.into_iter().try_fold(0u16, |m, h| h.join().map(|v| m.max(v)).map_err(|_| lost()))
        })?
    };
    let amax = bf16_to_f32(max_bits);
    if !amax.is_finite() {
        return Err(AstralError::Invalid(format!("bf16 nvfp4 quantise: largest magnitude {amax}")));
    }
    let s2 = modelopt_nvfp4_scale2(amax);
    let mut qs = vec![0u8; qs_len];
    let mut aux = vec![0u8; aux_len];
    let quant_rows = |row_ids: &[u32], qs_chunk: &mut [u8], aux_chunk: &mut [u8]| {
        for ((&row, qs_dst), aux_dst) in row_ids.iter().zip(qs_chunk.chunks_exact_mut(qs_row)).zip(aux_chunk.chunks_exact_mut(aux_row)) {
            let off = (row as usize) * row_bytes;
            quantize_bf16_rows(&b[off..off + row_bytes], qs_dst, aux_dst, s2);
        }
    };
    if chunk_rows >= n {
        quant_rows(rows, &mut qs, &mut aux);
    } else {
        std::thread::scope(|s| -> Result<()> {
            let hs: Vec<_> = rows
                .chunks(chunk_rows)
                .zip(qs.chunks_mut(chunk_rows * qs_row))
                .zip(aux.chunks_mut(chunk_rows * aux_row))
                .map(|((row_chunk, qs_chunk), aux_chunk)| s.spawn(move || quant_rows(row_chunk, qs_chunk, aux_chunk)))
                .collect();
            for h in hs {
                h.join().map_err(|_| lost())?;
            }
            Ok(())
        })?;
    }
    Ok(Nvfp4Planes { qs, aux, mat_scale: s2 })
}

/// L1 (v3.0.427): [`Nvfp4Planes`] `qs` / `aux` of `[n][k]` (k % 64 == 0) in the order of gemv.cu `astral_gemv_nvfp4_tc`: per
/// 16-row tile (rows past n zero) and 64-value group (four 16-value blocks), lane (g = lane / 4, t4 = lane % 4) holds 16
/// bytes, per block bytes 2 t4 and 2 t4 + 1 of row g, then of row g + 8 (an NVFP4 byte j holds values j and j + 8, so these
/// are the mma.m16n8k16 A fragment's k = 2 t4, 2 t4 + 1, 2 t4 + 8 and 2 t4 + 9); the scales as the group's four block bytes
/// per row of the tile. Returns (values, scales) of n.div_ceil(16) * 16 * k / 2 and n.div_ceil(16) * 16 * k / 16 bytes.
pub fn nvfp4_head_tiles(qs: &[u8], aux: &[u8], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    nvfp4_head_tiles_parallel(qs, aux, n, k, 1)
}

/// Parallel version of [`nvfp4_head_tiles`] partitioning `n.div_ceil(16)` 16-row tiles across up to `threads`
/// workers. Output bytes do not depend on `threads`.
pub fn nvfp4_head_tiles_parallel(qs: &[u8], aux: &[u8], n: usize, k: usize, threads: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if !k.is_multiple_of(64) || n.checked_mul(k / 2) != Some(qs.len()) || n.checked_mul(k / 16) != Some(aux.len()) {
        return Err(AstralError::Invalid(format!("nvfp4 head tiles: n {n} k {k}: {} value / {} scale bytes", qs.len(), aux.len())));
    }
    let (mtn, kgn, rb, kb) = (n.div_ceil(16), k / 64, k / 2, k / 16);
    let tq_tile = 16usize.checked_mul(rb).ok_or_else(|| AstralError::Invalid(format!("nvfp4 head tiles: tile size overflows for n {n} k {k}")))?;
    let ts_tile = 16usize.checked_mul(kb).ok_or_else(|| AstralError::Invalid(format!("nvfp4 head tiles: scale tile size overflows for n {n} k {k}")))?;
    let tq_len = mtn.checked_mul(tq_tile).ok_or_else(|| AstralError::Invalid(format!("nvfp4 head tiles: output size overflows for n {n} k {k}")))?;
    let ts_len = mtn.checked_mul(ts_tile).ok_or_else(|| AstralError::Invalid(format!("nvfp4 head tiles: scale output size overflows for n {n} k {k}")))?;
    let (mut tq, mut ts) = (vec![0u8; tq_len], vec![0u8; ts_len]);
    if mtn == 0 || kgn == 0 {
        return Ok((tq, ts));
    }
    let pack_tiles = |mt0: usize, count: usize, tq_chunk: &mut [u8], ts_chunk: &mut [u8]| {
        for local_mt in 0..count {
            let mt = mt0 + local_mt;
            for kg in 0..kgn {
                let tile = local_mt * kgn + kg;
                for lane in 0..32 {
                    let (g, t4) = (lane / 4, lane % 4);
                    for blk in 0..4 {
                        for (h, r) in [mt * 16 + g, mt * 16 + g + 8].into_iter().enumerate() {
                            if r < n {
                                let (src, dst) = (r * rb + (kg * 4 + blk) * 8 + 2 * t4, (tile * 32 + lane) * 16 + blk * 4 + 2 * h);
                                tq_chunk[dst..dst + 2].copy_from_slice(&qs[src..src + 2]);
                            }
                        }
                    }
                }
                for row in 0..16 {
                    let r = mt * 16 + row;
                    if r < n {
                        let (src, dst) = (r * kb + kg * 4, (tile * 16 + row) * 4);
                        ts_chunk[dst..dst + 4].copy_from_slice(&aux[src..src + 4]);
                    }
                }
            }
        }
    };

    let workers = threads.clamp(1, 16).min(mtn);
    if workers == 1 {
        pack_tiles(0, mtn, &mut tq, &mut ts);
        return Ok((tq, ts));
    }
    let chunk_tiles = mtn.div_ceil(workers);
    let lost = || AstralError::Invalid("nvfp4 head tiles: a worker panicked".into());
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(workers);
        let mut tq_rest = tq.as_mut_slice();
        let mut ts_rest = ts.as_mut_slice();
        for mt0 in (0..mtn).step_by(chunk_tiles) {
            let count = (mtn - mt0).min(chunk_tiles);
            let (tq_chunk, qr) = tq_rest.split_at_mut(count * tq_tile);
            tq_rest = qr;
            let (ts_chunk, sr) = ts_rest.split_at_mut(count * ts_tile);
            ts_rest = sr;
            handles.push(s.spawn(move || pack_tiles(mt0, count, tq_chunk, ts_chunk)));
        }
        for h in handles {
            h.join().map_err(|_| lost())?;
        }
        Ok(())
    })?;
    Ok((tq, ts))
}

/// L1 (v3.0.427): the row-major planes back from [`nvfp4_head_tiles`] (the padding rows dropped).
pub fn nvfp4_head_untile(tq: &[u8], ts: &[u8], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let (mtn, rb, kb) = (n.div_ceil(16), k / 2, k / 16);
    if !k.is_multiple_of(64) || tq.len() != mtn * 16 * rb || ts.len() != mtn * 16 * kb {
        return Err(AstralError::Invalid(format!("nvfp4 head untile: n {n} k {k}: {} value / {} scale bytes", tq.len(), ts.len())));
    }
    let kgn = k / 64;
    let (mut qs, mut aux) = (vec![0u8; n * rb], vec![0u8; n * kb]);
    for mt in 0..mtn {
        for kg in 0..kgn {
            let tile = mt * kgn + kg;
            for lane in 0..32 {
                let (g, t4) = (lane / 4, lane % 4);
                for blk in 0..4 {
                    for (h, r) in [mt * 16 + g, mt * 16 + g + 8].into_iter().enumerate() {
                        if r < n {
                            let (dst, src) = (r * rb + (kg * 4 + blk) * 8 + 2 * t4, (tile * 32 + lane) * 16 + blk * 4 + 2 * h);
                            qs[dst..dst + 2].copy_from_slice(&tq[src..src + 2]);
                        }
                    }
                }
            }
            for row in 0..16 {
                let r = mt * 16 + row;
                if r < n {
                    let (dst, src) = (r * kb + kg * 4, (tile * 16 + row) * 4);
                    aux[dst..dst + 4].copy_from_slice(&ts[src..src + 4]);
                }
            }
        }
    }
    Ok((qs, aux))
}

#[cfg(test)]
mod head_tile_tests {
    use super::*;

    #[test]
    fn tiles_place_fragments_and_round_trip() {
        let (n, k) = (37usize, 128usize);
        let qs: Vec<u8> = (0..n * k / 2).map(|i| (i * 131 % 251) as u8).collect();
        let aux: Vec<u8> = (0..n * k / 16).map(|i| (i * 7 % 0x7e) as u8).collect();
        let (tq, ts) = nvfp4_head_tiles(&qs, &aux, n, k).unwrap();
        assert_eq!((tq.len(), ts.len()), (48 * k / 2, 48 * k / 16));
        // Tile 0, group 1, lane (g 1, t4 2), block 3: bytes 4 and 5 of block 7 of row 1, then of row 9.
        let (g, t4, kg, blk) = (1usize, 2usize, 1usize, 3usize);
        let at = (kg * 32 + g * 4 + t4) * 16 + blk * 4;
        let b = |r: usize, j: usize| qs[r * k / 2 + (kg * 4 + blk) * 8 + 2 * t4 + j];
        assert_eq!(&tq[at..at + 4], &[b(g, 0), b(g, 1), b(g + 8, 0), b(g + 8, 1)]);
        // Row 5's scales of group 1 in tile 0.
        assert_eq!(&ts[(kg * 16 + 5) * 4..(kg * 16 + 5) * 4 + 4], &aux[5 * k / 16 + 4..5 * k / 16 + 8]);
        // Rows 37..48 of the last tile are zero.
        let last = 2 * (k / 64);
        for kg in 0..k / 64 {
            for lane in 0..32 {
                let (g, at) = (lane / 4, ((last + kg) * 32 + lane) * 16);
                for blk in 0..4 {
                    let o = at + blk * 4;
                    assert_eq!(&tq[o + 2..o + 4], &[0, 0]);
                    if 32 + g >= n {
                        assert_eq!(&tq[o..o + 2], &[0, 0]);
                    }
                }
            }
        }
        assert_eq!(nvfp4_head_untile(&tq, &ts, n, k).unwrap(), (qs, aux));
    }

    #[test]
    fn parallel_tiles_match_serial_and_round_trip() {
        for (n, k) in [(37usize, 128usize), (1, 64), (16, 64), (17, 192), (113, 128), (0, 64)] {
            let qs: Vec<u8> = (0..n * k / 2).map(|i| (i * 131 % 251) as u8).collect();
            let aux: Vec<u8> = (0..n * k / 16).map(|i| (i * 7 % 0x7e) as u8).collect();
            let (want_tq, want_ts) = nvfp4_head_tiles(&qs, &aux, n, k).unwrap();
            for threads in [1usize, 4, 7] {
                let (tq, ts) = nvfp4_head_tiles_parallel(&qs, &aux, n, k, threads).unwrap();
                assert_eq!((&tq, &ts), (&want_tq, &want_ts), "n={n} k={k} threads={threads}");
                assert_eq!(nvfp4_head_untile(&tq, &ts, n, k).unwrap(), (qs.clone(), aux.clone()), "untile n={n} k={k} threads={threads}");
            }
        }
        assert!(nvfp4_head_tiles_parallel(&[0u8; 32], &[0u8; 4], 1, 32, 4).is_err());
        assert!(nvfp4_head_tiles_parallel(&[0u8; 31], &[0u8; 4], 1, 64, 4).is_err());
        assert!(nvfp4_head_tiles_parallel(&[0u8; 32], &[0u8; 3], 1, 64, 4).is_err());
    }

    #[test]
    fn bf16_quantise_does_not_depend_on_threads() {
        let (n, k) = (300usize, 64usize);
        let b: Vec<u8> = (0..n * k)
            .flat_map(|i| {
                let v = ((i * 7919 % 2000) as f32 - 1000.0) * 1e-3;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let (a, c) = (quantize_bf16_nvfp4(&b, n, k, 1).unwrap(), quantize_bf16_nvfp4(&b, n, k, 7).unwrap());
        assert_eq!((a.qs, a.aux, a.mat_scale.to_bits()), (c.qs, c.aux, c.mat_scale.to_bits()));
    }

    #[test]
    fn bf16_nvfp4_rows_matches_gather_across_threads_and_validates() {
        let (total_rows, k) = (97usize, 64usize);
        let b: Vec<u8> = (0..total_rows * k)
            .flat_map(|i| {
                let row = i / k;
                let v = if row == 11 { 0.0f32 } else { ((i * 7919 % 2003) as f32 - 1001.0) * 1e-3 };
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let rows: Vec<u32> = vec![0, 3, 11, 17, 42, 43, 60, 79, 96, 5, 11];
        let gathered: Vec<u8> = rows.iter().flat_map(|&r| b[r as usize * k * 2..(r as usize + 1) * k * 2].iter().copied()).collect();
        let want = quantize_bf16_nvfp4(&gathered, rows.len(), k, 1).unwrap();
        for threads in [1usize, 4, 7] {
            let got = quantize_bf16_nvfp4_rows(&b, total_rows, k, &rows, threads).unwrap();
            assert_eq!((got.qs, got.aux, got.mat_scale.to_bits()), (want.qs.clone(), want.aux.clone(), want.mat_scale.to_bits()), "threads={threads}");
        }
        let empty = quantize_bf16_nvfp4_rows(&b, total_rows, k, &[], 4).unwrap();
        assert_eq!((empty.qs.len(), empty.aux.len(), empty.mat_scale), (0, 0, 1.0));

        // Out-of-bounds row index and invalid dimensions.
        assert!(quantize_bf16_nvfp4_rows(&b, total_rows, k, &[0, total_rows as u32], 4).is_err());
        assert!(quantize_bf16_nvfp4_rows(&[], 0, k, &[0], 4).is_err());
        assert!(quantize_bf16_nvfp4_rows(&b, total_rows, 48, &[0], 4).is_err());
        assert!(quantize_bf16_nvfp4_rows(&b[..b.len() - 2], total_rows, k, &[0], 4).is_err());

        // Non-finite values in selected rows are rejected; unselected rows are ignored.
        for bad_bits in [0x7f80u16, 0xff80, 0x7fc0] {
            let mut bad = b.clone();
            let sel_off = (42 * k + 7) * 2;
            bad[sel_off..sel_off + 2].copy_from_slice(&bad_bits.to_le_bytes());
            assert!(quantize_bf16_nvfp4_rows(&bad, total_rows, k, &rows, 4).is_err());

            let mut unsel = b.clone();
            let unsel_off = (2 * k + 3) * 2;
            unsel[unsel_off..unsel_off + 2].copy_from_slice(&bad_bits.to_le_bytes());
            let got = quantize_bf16_nvfp4_rows(&unsel, total_rows, k, &rows, 4).unwrap();
            assert_eq!((got.qs, got.aux, got.mat_scale.to_bits()), (want.qs.clone(), want.aux.clone(), want.mat_scale.to_bits()));
        }
    }
}

/// Q4-13M: the ModelOpt matrix factor for values whose largest magnitude is `amax`: `amax / (6 * 448)`, or 1
/// for an all-zero matrix (its blocks then all quantise to zero).
pub fn modelopt_nvfp4_scale2(amax: f32) -> f32 {
    if amax > 0.0 {
        amax / (6.0 * 448.0)
    } else {
        1.0
    }
}

#[cfg(test)]
mod modelopt_tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    #[test]
    fn e4m3fn_reference_points() {
        assert_eq!(e4m3fn_value(0x38), 1.0);
        assert_eq!(e4m3fn_value(0x7e), 448.0);
        assert_eq!(e4m3fn_value(0x01), 2f32.powi(-9));
        assert_eq!(e4m3fn_value(0xb8), -1.0);
        assert!(e4m3fn_value(0x7f).is_nan() && e4m3fn_value(0xff).is_nan());
        // Every positive, non-NaN byte decodes the same through the ggml UE4M3 path.
        for x in 0u8..0x7f {
            assert_eq!(e4m3fn_value(x), 2.0 * ue4m3_scale_ggml(x), "0x{x:02x}");
        }
    }

    #[test]
    fn conversion_is_bit_exact() {
        let (n, k) = (24usize, 96usize);
        let mut s = 7u64;
        let weight: Vec<u8> = (0..n * k / 2).map(|_| lcg(&mut s) as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|_| (lcg(&mut s) % 0x7f) as u8).collect();
        let s2 = 3.7e-4f32;
        let p = modelopt_nvfp4_to_planes(&weight, &scales, s2, n, k).unwrap();
        for r in 0..n {
            for c in 0..k {
                // ModelOpt definition: value 2i low nibble, 2i+1 high nibble; E4M3 per 16; global factor.
                let b = weight[r * k / 2 + c / 2];
                let code = if c % 2 == 0 { b & 0x0f } else { b >> 4 };
                let want = e2m1_value(code) * e4m3fn_value(scales[r * k / 16 + c / 16]) * s2;
                // Engine definition: repack_nvfp4 planes decoded as dequant_nvfp4 does.
                let (sb, j) = (c / 16, c % 16);
                let q = p.qs[r * k / 2 + sb * 8 + j % 8];
                let ecode = if j < 8 { q & 0x0f } else { q >> 4 };
                let got = KVALUES_FP4[ecode as usize] as f32 * ue4m3_scale_ggml(p.aux[r * k / 16 + sb]) * p.mat_scale;
                // E2M1 code 8 is -0 in ModelOpt and +0 in the engine table: equal values, so a product
                // adds the same to any accumulator (only an all-zero dot product can differ in the sign of 0).
                assert!(got.to_bits() == want.to_bits() || (got == 0.0 && want == 0.0), "row {r} col {c}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn modelopt_quantise_round_trips_within_half_a_step() {
        let (n, k) = (6usize, 64usize);
        let mut s = 11u64;
        let mut x: Vec<f32> = (0..n * k).map(|_| ((lcg(&mut s) % 20001) as f32 - 10000.0) * 1e-5).collect();
        x[5] = 0.0;
        x[16..32].fill(0.0);
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s2 = modelopt_nvfp4_scale2(amax);
        let (w, sc) = quantize_modelopt_nvfp4(&x, n, k, s2).unwrap();
        assert!(sc[1] == 0 && sc.iter().all(|&c| c & 0x80 == 0 && c != 0x7f));
        // Dequantised exactly as the CPU reference does (ModelOpt definition).
        for (i, &v) in x.iter().enumerate() {
            let b = w[i / 2];
            let code = if i % 2 == 0 { b & 0x0f } else { b >> 4 };
            let d = e4m3fn_value(sc[i / 16]) * s2;
            let got = e2m1_value(code) * d;
            // The largest E2M1 step is 2 (between 4 and 6); within a block the scale fits amax, so the error is at most
            // half a step of the block's grid, plus the scale's own rounding (|amax / d - 6| covers it).
            let bmax = x[i / 16 * 16..i / 16 * 16 + 16].iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!((got - v).abs() <= d.max(bmax / 6.0) * 1.0 + 1e-12, "value {i}: {v} -> {got} (d {d})");
            if v == 0.0 {
                assert_eq!(code, 0, "zero {i}");
            }
            assert!(got.signum() * v.signum() >= 0.0 || got == 0.0, "sign {i}");
        }
        // The engine's planes decode the same values.
        let p = modelopt_nvfp4_to_planes(&w, &sc, s2, n, k).unwrap();
        assert_eq!(p.mat_scale, s2);
        assert!(quantize_modelopt_nvfp4(&x[..10], 1, 10, s2).is_err());
        assert!(quantize_modelopt_nvfp4(&x, n, k, 0.0).is_err());
        let mut bad = x.clone();
        bad[3] = f32::NAN;
        assert!(quantize_modelopt_nvfp4(&bad, n, k, s2).is_err());
    }

    #[test]
    fn modelopt_quantise_hits_exact_grid_values() {
        // A block whose values are on the grid of scale 1 (amax 6): with s2 = 1/448... use s2 so that the scale is exactly 1.
        let x: Vec<f32> = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0].to_vec();
        let (w, sc) = quantize_modelopt_nvfp4(&x, 1, 16, 1.0).unwrap();
        assert_eq!(e4m3fn_value(sc[0]), 1.0);
        for (i, &v) in x.iter().enumerate() {
            let code = if i % 2 == 0 { w[i / 2] & 0x0f } else { w[i / 2] >> 4 };
            assert_eq!(e2m1_value(code), v, "value {i}");
        }
        assert_eq!(modelopt_nvfp4_scale2(0.0), 1.0);
        assert_eq!(modelopt_nvfp4_scale2(2688.0), 1.0);
    }

    #[test]
    fn static_e4m3_table_matches_e4m3fn_value() {
        for c in 0u8..0x7f {
            assert_eq!(E4M3_POS_SCALES[c as usize].to_bits(), e4m3fn_value(c).to_bits(), "code 0x{c:02x}");
        }
    }

    #[test]
    fn modelopt_scaled_midpoints_match_reference_level_search() {
        // The pre-fusion encoder compares distances after a single division. Exercise both sides of every tie.
        for s2 in [0.1f32, 0.3, 0.7, 1.1, 1.9, 3.7e-4] {
            for midpoint in [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] {
                let x = midpoint * s2;
                let mut block = [0.0f32; 16];
                block[..4].copy_from_slice(&[x.next_down(), x, x.next_up(), 6.0 * s2]);
                let (bytes, scales) = quantize_modelopt_nvfp4(&block, 1, 16, s2).unwrap();
                assert_eq!(scales, [0x38]);
                for (i, &v) in block.iter().take(3).enumerate() {
                    let t = v / s2;
                    let mut best = 0;
                    for code in 1..8 {
                        let a = (t - e2m1_value(code)).abs();
                        let b = (t - e2m1_value(best)).abs();
                        if a < b || (a == b && code % 2 == 0) {
                            best = code;
                        }
                    }
                    assert_eq!((bytes[i / 2] >> (4 * (i % 2))) & 15, best, "s2={s2}, v={v}");
                }
            }
        }
    }

    #[test]
    fn modelopt_quantise_midpoints_zero_blocks_and_subnormal_scales() {
        // Exact midpoints with scale d = 1.0 (amax = 6.0, s2 = 1.0): ties round to even code; -0.0 and -0.25 map to 0.
        let mids: [f32; 16] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -0.0];
        let want: [u8; 16] = [0, 2, 2, 4, 4, 6, 6, 7, 0, 2 | 8, 2 | 8, 4 | 8, 4 | 8, 6 | 8, 6 | 8, 0];
        let (w, sc) = quantize_modelopt_nvfp4(&mids, 1, 16, 1.0).unwrap();
        assert_eq!(e4m3fn_value(sc[0]), 1.0);
        for (i, &expected) in want.iter().enumerate() {
            let code = if i % 2 == 0 { w[i / 2] & 0x0f } else { w[i / 2] >> 4 };
            assert_eq!(code, expected, "midpoint {i} ({})", mids[i]);
        }

        // All-zero block emits scale 0 and all-zero nibbles without dividing.
        let zeros = [0.0f32; 16];
        let (zw, zsc) = quantize_modelopt_nvfp4(&zeros, 1, 16, 1.0).unwrap();
        assert_eq!(zsc, [0u8]);
        assert_eq!(zw, [0u8; 8]);

        // Division also works for positive subnormal d where 1.0 / d overflows.
        let sub_s2 = f32::from_bits(0x0001_0000); // positive subnormal (~9.18e-41); 1.0 / d is +inf
        let sub_d = e4m3fn_value(0x38) * sub_s2; // scale 1.0 * sub_s2
        assert!(sub_d > 0.0 && !(1.0 / sub_d).is_finite());
        let sub_x: [f32; 16] =
            [0.0, 0.5 * sub_d, sub_d, 1.5 * sub_d, 2.0 * sub_d, 3.0 * sub_d, 4.0 * sub_d, 6.0 * sub_d, -0.5 * sub_d, -sub_d, -1.5 * sub_d, -2.0 * sub_d, -3.0 * sub_d, -4.0 * sub_d, -6.0 * sub_d, 0.0];
        let (sw, ssc) = quantize_modelopt_nvfp4(&sub_x, 1, 16, sub_s2).unwrap();
        assert_eq!(ssc[0], 0x38);
        let sub_want: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 1 | 8, 2 | 8, 3 | 8, 4 | 8, 5 | 8, 6 | 8, 7 | 8, 0];
        for (i, &expected) in sub_want.iter().enumerate() {
            let code = if i % 2 == 0 { sw[i / 2] & 0x0f } else { sw[i / 2] >> 4 };
            assert_eq!(code, expected, "subnormal value {i}");
        }
    }

    #[test]
    fn bf16_quantise_matches_modelopt_plus_to_planes_and_rejects_non_finite() {
        let (n, k) = (41usize, 64usize);
        let mut s = 0x5eed_cafe_1234_5678u64;
        let mut bf16_bytes = Vec::with_capacity(n * k * 2);
        let mut f32_vals = Vec::with_capacity(n * k);
        for r in 0..n {
            for c in 0..k {
                let bits: u16 = if r == 7 {
                    0 // all-zero row
                } else if r == 13 && c < 16 {
                    // exact midpoints and signs
                    let v = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -0.0][c];
                    (v.to_bits() >> 16) as u16
                } else {
                    let v = ((lcg(&mut s) % 20001) as f32 - 10000.0) * 1e-4;
                    (v.to_bits() >> 16) as u16
                };
                bf16_bytes.extend_from_slice(&bits.to_le_bytes());
                f32_vals.push(bf16_to_f32(bits));
            }
        }
        let amax = f32_vals.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s2 = modelopt_nvfp4_scale2(amax);
        let (w, sc) = quantize_modelopt_nvfp4(&f32_vals, n, k, s2).unwrap();
        let expected = modelopt_nvfp4_to_planes(&w, &sc, s2, n, k).unwrap();

        for threads in [1usize, 4, 8] {
            let got = quantize_bf16_nvfp4(&bf16_bytes, n, k, threads).unwrap();
            assert_eq!(got.mat_scale.to_bits(), expected.mat_scale.to_bits(), "threads {threads}");
            assert_eq!(got.qs, expected.qs, "qs mismatch for threads {threads}");
            assert_eq!(got.aux, expected.aux, "aux mismatch for threads {threads}");
        }

        // All-zero BF16 matrix.
        let zeros = vec![0u8; 2 * 16 * 2];
        let zp = quantize_bf16_nvfp4(&zeros, 2, 16, 2).unwrap();
        assert_eq!((zp.qs, zp.aux, zp.mat_scale), (vec![0u8; 16], vec![0u8; 2], 1.0));

        // Non-finite BF16 values (Inf and NaN) are rejected.
        let mut with_inf = bf16_bytes.clone();
        with_inf[6..8].copy_from_slice(&0x7f80u16.to_le_bytes());
        assert!(quantize_bf16_nvfp4(&with_inf, n, k, 4).is_err());

        let mut with_nan = bf16_bytes.clone();
        with_nan[10..12].copy_from_slice(&0x7fc0u16.to_le_bytes());
        assert!(quantize_bf16_nvfp4(&with_nan, n, k, 4).is_err());
    }

    #[test]
    fn refuses_bad_scales_and_stacks_equal_factors() {
        let w = vec![0u8; 16];
        assert!(modelopt_nvfp4_to_planes(&w, &[0x38, 0x80], 1.0, 1, 32).is_err());
        assert!(modelopt_nvfp4_to_planes(&w, &[0x38, 0x7f], 1.0, 1, 32).is_err());
        assert!(modelopt_nvfp4_to_planes(&w, &[0x38, 0x38], 0.0, 1, 32).is_err());
        assert!(modelopt_nvfp4_to_planes(&w, &[0x38, 0x38], f32::NAN, 1, 32).is_err());
        assert!(modelopt_nvfp4_to_planes(&w[..8], &[0x38, 0x38], 1.0, 1, 32).is_err());
        let a = modelopt_nvfp4_to_planes(&w, &[0x38, 0x30], 0.5, 1, 32).unwrap();
        let b = modelopt_nvfp4_to_planes(&[0x21; 16], &[0x40, 0x38], 0.5, 1, 32).unwrap();
        let g = stack_nvfp4_rows(&[&a, &b]).unwrap();
        assert_eq!((g.qs.len(), g.aux, g.mat_scale), (32, vec![0x38, 0x30, 0x40, 0x38], 0.5));
        let c = modelopt_nvfp4_to_planes(&w, &[0x38, 0x38], 0.25, 1, 32).unwrap();
        assert!(stack_nvfp4_rows(&[&a, &c]).is_err());
    }

    #[test]
    fn to_planes_into_matches_and_validates() {
        let (n, k) = (17usize, 64usize);
        let mut s = 99u64;
        let weight: Vec<u8> = (0..n * k / 2).map(|_| lcg(&mut s) as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|_| (lcg(&mut s) % 0x7f) as u8).collect();
        let s2 = 1.25e-3f32;
        let want = modelopt_nvfp4_to_planes(&weight, &scales, s2, n, k).unwrap();
        let mut qs = vec![0xaa; n * k / 2];
        let mut aux = vec![0xbb; n * k / 16];
        modelopt_nvfp4_to_planes_into(&weight, &scales, s2, n, k, &mut qs, &mut aux).unwrap();
        assert_eq!(qs, want.qs);
        assert_eq!(aux, want.aux);

        // Invalid dimensions and output buffer sizes.
        let w = vec![0u8; 16];
        let sc = [0x38u8, 0x38];
        let (mut q_ok, mut a_ok) = (vec![0u8; 16], vec![0u8; 2]);
        assert!(modelopt_nvfp4_to_planes_into(&w[..12], &[0x38], 1.0, 1, 24, &mut q_ok[..12], &mut a_ok[..1]).is_err());
        assert!(modelopt_nvfp4_to_planes_into(&w[..8], &sc, 1.0, 1, 32, &mut q_ok, &mut a_ok).is_err());
        assert!(modelopt_nvfp4_to_planes_into(&w, &sc[..1], 1.0, 1, 32, &mut q_ok, &mut a_ok).is_err());
        assert!(modelopt_nvfp4_to_planes_into(&w, &sc, 1.0, 1, 32, &mut q_ok[..8], &mut a_ok).is_err());
        assert!(modelopt_nvfp4_to_planes_into(&w, &sc, 1.0, 1, 32, &mut q_ok, &mut a_ok[..1]).is_err());

        // Non-positive, NaN, or infinite weight_scale_2.
        for bad_s2 in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(modelopt_nvfp4_to_planes_into(&w, &sc, bad_s2, 1, 32, &mut q_ok, &mut a_ok).is_err());
        }

        // Negative or NaN block scales.
        assert!(modelopt_nvfp4_to_planes_into(&w, &[0x38, 0x80], 1.0, 1, 32, &mut q_ok, &mut a_ok).is_err());
        assert!(modelopt_nvfp4_to_planes_into(&w, &[0x38, 0x7f], 1.0, 1, 32, &mut q_ok, &mut a_ok).is_err());
    }
}

/// Quantises f32 values (k % 64 == 0 per row; any number of rows) to GGML NVFP4 blocks (36
/// bytes per 64 values: four ue4m3 sub-block scales, then e2m1 nibbles over the doubled
/// [`KVALUES_FP4`] table), the input of [`repack_nvfp4`]. Each 16-value sub-block takes the
/// smallest scale that fits its largest magnitude; values round to the nearest level.
pub fn quantize_nvfp4(x: &[f32]) -> Result<Vec<u8>> {
    if !x.len().is_multiple_of(64) {
        return Err(AstralError::Invalid(format!("nvfp4: {} values is not a multiple of 64", x.len())));
    }
    // Scale codes by value (0x7F decodes to zero; skip it).
    let mut codes: Vec<(f32, u8)> = (1u8..0x7f).map(|c| (ue4m3_scale_ggml(c), c)).filter(|(v, _)| *v > 0.0).collect();
    codes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::with_capacity(x.len() / 64 * 36);
    for blk in x.as_chunks::<64>().0 {
        let mut scales = [0u8; 4];
        let mut qs = [0u8; 32];
        for sb in 0..4 {
            let v = &blk[sb * 16..sb * 16 + 16];
            let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            if amax == 0.0 {
                continue;
            }
            let want = amax / 12.0;
            let i = codes.partition_point(|(val, _)| *val < want).min(codes.len() - 1);
            let (d, code) = codes[i];
            scales[sb] = code;
            for (j, &xv) in v.iter().enumerate() {
                let t = xv / d;
                let mut best = 0usize;
                for (q, &kv) in KVALUES_FP4.iter().enumerate() {
                    if (t - kv as f32).abs() < (t - KVALUES_FP4[best] as f32).abs() {
                        best = q;
                    }
                }
                let byte = &mut qs[sb * 8 + (j % 8)];
                if j < 8 {
                    *byte |= best as u8;
                } else {
                    *byte |= (best as u8) << 4;
                }
            }
        }
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

/// Quantises f32 values to GGUF Q8_0 blocks (`{ f16 d; i8 qs[32] }`) exactly as ggml's
/// `quantize_row_q8_0_ref`: `d = amax / 127`, `q = round(x / d)` with the unrounded `d`, and
/// `d` stored as f16. Non-finite inputs and scales are rejected.
pub fn quantize_q8_0(x: &[f32]) -> Result<Vec<u8>> {
    let mut out = vec![0; x.len() / 32 * 34];
    quantize_q8_0_into(x, &mut out)?;
    Ok(out)
}

/// Encodes GGUF Q8_0 directly into a buffer of 34 bytes per 32 values.
pub fn quantize_q8_0_into(x: &[f32], out: &mut [u8]) -> Result<()> {
    if !x.len().is_multiple_of(32) || out.len() != x.len() / 32 * 34 {
        return Err(AstralError::Invalid(format!("q8_0: {} values do not fit {} bytes of blocks", x.len(), out.len())));
    }
    for (block, (blk, q)) in x.as_chunks::<32>().0.iter().zip(out.as_chunks_mut::<34>().0).enumerate() {
        let mut amax = 0f32;
        for (col, &v) in blk.iter().enumerate() {
            if !v.is_finite() {
                return Err(AstralError::Invalid(format!("q8_0: non-finite input at block {block}, lane {col}")));
            }
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = f32_to_f16(d);
        if dh == 0x7c00 || !id.is_finite() {
            return Err(AstralError::Invalid(format!("q8_0: non-finite scale or inverse at block {block}")));
        }
        q[..2].copy_from_slice(&dh.to_le_bytes());
        for (byte, &v) in q[2..].iter_mut().zip(blk) {
            *byte = ((v * id).round() as i8) as u8;
        }
    }
    Ok(())
}

fn bf16_q8_rows(b: &[u8], k: usize, max: u8) -> Result<usize> {
    let row_bytes = k.checked_mul(2).ok_or_else(|| AstralError::Invalid(format!("bf16 q8_0: row width {k} overflows")))?;
    if k == 0 || !k.is_multiple_of(32) || !b.len().is_multiple_of(row_bytes) || !(1..=127).contains(&max) {
        return Err(AstralError::Invalid(format!("bf16 q8_0 (max {max}): {} bytes are not BF16 rows of {k} values (a multiple of 32)", b.len())));
    }
    Ok(b.len() / row_bytes)
}

fn quantize_bf16_q8_0_slice(src_chunk: &[u8], qs_chunk: &mut [u8], sc_chunk: &mut [u8], base_block: usize, max: u8) -> Result<()> {
    let m = f32::from(max);
    for (local_bi, ((src_blk, qs_blk), sc_blk)) in src_chunk.as_chunks::<64>().0.iter().zip(qs_chunk.as_chunks_mut::<32>().0).zip(sc_chunk.as_chunks_mut::<2>().0).enumerate() {
        let bi = base_block + local_bi;
        let mut g = [0f32; 32];
        let mut amax = 0f32;
        for (lane, (v, c)) in g.iter_mut().zip(src_blk.as_chunks::<2>().0).enumerate() {
            let val = f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16);
            if !val.is_finite() {
                return Err(AstralError::Invalid(format!("bf16 q8_0 (max {max}): non-finite input at block {bi}, lane {lane}")));
            }
            *v = val;
            amax = amax.max(val.abs());
        }
        let d = amax / m;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = f32_to_f16(d);
        if dh == 0x7c00 || !id.is_finite() {
            return Err(AstralError::Invalid(format!("bf16 q8_0 (max {max}): non-finite scale or inverse at block {bi}")));
        }
        *sc_blk = dh.to_le_bytes();
        for (byte, &v) in qs_blk.iter_mut().zip(&g) {
            *byte = ((v * id).round().clamp(-m, m) as i8) as u8;
        }
    }
    Ok(())
}

/// Quantizes BF16 rows `[n][k]` (little-endian bytes, `k > 0`, `k % 32 == 0`) directly into split
/// Q8_0 planes (`qs`: `[n][k]` int8 values, `sc`: `[n][k / 32]` f16 scales), limiting quantized
/// values to ±`max` (`1..=127`), across up to `threads` workers. The output planes do not depend on
/// `threads`.
pub fn quantize_bf16_q8_0_planes_into(b: &[u8], k: usize, max: u8, threads: usize, qs: &mut [u8], sc: &mut [u8]) -> Result<()> {
    let n = bf16_q8_rows(b, k, max)?;
    let sc_row = k / 16;
    if qs.len() != n * k || sc.len() != n * sc_row {
        return Err(AstralError::Invalid(format!("bf16 q8_0 (max {max}): plane sizes ({}, {}) do not match [{n}][{k}] (expected {}, {})", qs.len(), sc.len(), n * k, n * sc_row)));
    }
    if n == 0 {
        return Ok(());
    }
    let bpr = k / 32;
    let workers = threads.clamp(1, 16).min(n);
    if workers == 1 {
        return quantize_bf16_q8_0_slice(b, qs, sc, 0, max);
    }
    let chunk_rows = n.div_ceil(workers);
    let lost = || AstralError::Invalid("bf16 q8_0 quantise: a worker panicked".into());
    let results: Vec<Result<()>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        let mut qs_rest = qs;
        let mut sc_rest = sc;
        for r0 in (0..n).step_by(chunk_rows) {
            let count = (n - r0).min(chunk_rows);
            let src_chunk = &b[r0 * 2 * k..(r0 + count) * 2 * k];
            let (qs_chunk, qr) = qs_rest.split_at_mut(count * k);
            qs_rest = qr;
            let (sc_chunk, sr) = sc_rest.split_at_mut(count * sc_row);
            sc_rest = sr;
            handles.push(s.spawn(move || quantize_bf16_q8_0_slice(src_chunk, qs_chunk, sc_chunk, r0 * bpr, max)));
        }
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(lost()))).collect()
    });
    for res in results {
        res?;
    }
    Ok(())
}

/// Allocates and fills split Q8_0 planes `(qs, sc)` directly from BF16 rows `[n][k]` across up to
/// `threads` workers (see [`quantize_bf16_q8_0_planes_into`]).
pub fn quantize_bf16_q8_0_planes(b: &[u8], k: usize, max: u8, threads: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let n = bf16_q8_rows(b, k, max)?;
    let mut qs = vec![0u8; n * k];
    let mut sc = vec![0u8; n * (k / 16)];
    quantize_bf16_q8_0_planes_into(b, k, max, threads, &mut qs, &mut sc)?;
    Ok((qs, sc))
}

/// Row-indexed variant of [`quantize_bf16_q8_0_planes_into`]: quantizes the selected row indices `rows`
/// directly from the full BF16 slice `b` (`[total_rows][k]`) into split Q8_0 planes `(qs, sc)` across
/// up to `threads` workers. Output planes match gathering `rows` and calling
/// [`quantize_bf16_q8_0_planes_into`] bit for bit and do not depend on `threads`.
pub fn quantize_bf16_q8_0_planes_rows_into(b: &[u8], k: usize, rows: &[u32], max: u8, threads: usize, qs: &mut [u8], sc: &mut [u8]) -> Result<()> {
    let total_rows = bf16_q8_rows(b, k, max)?;
    let n = rows.len();
    let sc_row = k / 16;
    if n.checked_mul(k) != Some(qs.len()) || n.checked_mul(sc_row) != Some(sc.len()) {
        return Err(AstralError::Invalid(format!("bf16 q8_0 (max {max}): plane sizes ({}, {}) do not match [{n}][{k}]", qs.len(), sc.len())));
    }
    if let Some((i, &row)) = rows.iter().enumerate().find(|&(_, &row)| (row as usize) >= total_rows) {
        return Err(AstralError::Invalid(format!("bf16 q8_0 (max {max}): row index {row} at position {i} out of bounds for {total_rows} rows")));
    }
    if n == 0 {
        return Ok(());
    }
    let row_bytes = k * 2;
    let bpr = k / 32;
    let quant_rows = |r0: usize, row_ids: &[u32], qs_chunk: &mut [u8], sc_chunk: &mut [u8]| -> Result<()> {
        for (local_r, ((&src_row, qs_row), sc_row_dst)) in row_ids.iter().zip(qs_chunk.chunks_exact_mut(k)).zip(sc_chunk.chunks_exact_mut(sc_row)).enumerate() {
            let off = (src_row as usize) * row_bytes;
            quantize_bf16_q8_0_slice(&b[off..off + row_bytes], qs_row, sc_row_dst, (r0 + local_r) * bpr, max)?;
        }
        Ok(())
    };

    let workers = threads.clamp(1, 16).min(n);
    if workers == 1 {
        return quant_rows(0, rows, qs, sc);
    }
    let chunk_rows = n.div_ceil(workers);
    let lost = || AstralError::Invalid("bf16 q8_0 quantise: a worker panicked".into());
    let results: Vec<Result<()>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        let mut qs_rest = qs;
        let mut sc_rest = sc;
        for r0 in (0..n).step_by(chunk_rows) {
            let count = (n - r0).min(chunk_rows);
            let row_chunk = &rows[r0..r0 + count];
            let (qs_chunk, qr) = qs_rest.split_at_mut(count * k);
            qs_rest = qr;
            let (sc_chunk, sr) = sc_rest.split_at_mut(count * sc_row);
            sc_rest = sr;
            handles.push(s.spawn(move || quant_rows(r0, row_chunk, qs_chunk, sc_chunk)));
        }
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(lost()))).collect()
    });
    for res in results {
        res?;
    }
    Ok(())
}

/// Allocates and fills split Q8_0 planes `(qs, sc)` for the selected row indices `rows` directly from
/// BF16 matrix `b` across up to `threads` workers (see [`quantize_bf16_q8_0_planes_rows_into`]).
pub fn quantize_bf16_q8_0_planes_rows(b: &[u8], k: usize, rows: &[u32], max: u8, threads: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let _ = bf16_q8_rows(b, k, max)?;
    let n = rows.len();
    let qs_len = n.checked_mul(k).ok_or_else(|| AstralError::Invalid(format!("bf16 q8_0 (max {max}): plane size overflows for [{n}][{k}]")))?;
    let sc_len = n.checked_mul(k / 16).ok_or_else(|| AstralError::Invalid(format!("bf16 q8_0 (max {max}): scale plane size overflows for [{n}][{k}]")))?;
    let mut qs = vec![0u8; qs_len];
    let mut sc = vec![0u8; sc_len];
    quantize_bf16_q8_0_planes_rows_into(b, k, rows, max, threads, &mut qs, &mut sc)?;
    Ok((qs, sc))
}

/// L4 (v3.0.435): Astral's repacked Q8_0 values plane (`qs` [n][k] int8, every value in -32..=31) as six-bit rows of
/// `3 k / 4` bytes: `k / 2` bytes of low nibbles (byte b: value 2 b low, 2 b + 1 high) then `k / 4` bytes of high bit pairs
/// (u16 i, little-endian: value 8 i + j in bits 2 j and 2 j + 1); a value is its six-bit two's complement. k % 32 == 0.
pub fn pack_q6_rows(qs: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    let threads = if n.saturating_mul(k) >= 65_536 { std::thread::available_parallelism().map_or(4, |p| p.get()).min(16) } else { 1 };
    pack_q6_rows_parallel(qs, n, k, threads)
}

/// Parallel version of [`pack_q6_rows`] partitioning rows across up to `threads` workers.
/// Output bytes do not depend on `threads`.
pub fn pack_q6_rows_parallel(qs: &[u8], n: usize, k: usize, threads: usize) -> Result<Vec<u8>> {
    if k == 0 || !k.is_multiple_of(32) || n.checked_mul(k) != Some(qs.len()) {
        return Err(AstralError::Invalid(format!("q6 pack: {} bytes are not {n} rows of {k} (a multiple of 32)", qs.len())));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let rb = k / 4 * 3;
    let mut out = vec![0u8; n * rb];
    let pack_chunk = |r0: usize, src_chunk: &[u8], dst_chunk: &mut [u8]| -> Result<()> {
        for (local_r, (src, dst)) in src_chunk.chunks_exact(k).zip(dst_chunk.chunks_exact_mut(rb)).enumerate() {
            let r = r0 + local_r;
            let (lo, hi) = dst.split_at_mut(k / 2);
            for (i, g) in src.as_chunks::<8>().0.iter().enumerate() {
                let mut h = 0u16;
                for (j, &b) in g.iter().enumerate() {
                    let v = b as i8;
                    if !(-32..=31).contains(&v) {
                        return Err(AstralError::Invalid(format!("q6 pack: value {v} at row {r}, column {}", 8 * i + j)));
                    }
                    let u = (v as u8) & 0x3f;
                    lo[4 * i + j / 2] |= (u & 0xf) << (4 * (j % 2));
                    h |= u16::from(u >> 4) << (2 * j);
                }
                hi[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        Ok(())
    };

    let workers = threads.clamp(1, 16).min(n);
    if workers == 1 {
        pack_chunk(0, qs, &mut out)?;
        return Ok(out);
    }
    let chunk_rows = n.div_ceil(workers);
    let lost = || AstralError::Invalid("q6 pack: a worker panicked".into());
    let results: Vec<Result<()>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        let mut dst_rest = out.as_mut_slice();
        for r0 in (0..n).step_by(chunk_rows) {
            let count = (n - r0).min(chunk_rows);
            let src_chunk = &qs[r0 * k..(r0 + count) * k];
            let (dst_chunk, dr) = dst_rest.split_at_mut(count * rb);
            dst_rest = dr;
            handles.push(s.spawn(move || pack_chunk(r0, src_chunk, dst_chunk)));
        }
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(lost()))).collect()
    });
    for res in results {
        res?;
    }
    Ok(out)
}

/// Quantises f32 rows (`n` x `k`, k % 32 == 0) to Q8_0 in Astral's repacked layout (int8 values
/// [n][k], f16 block scales [n][k/32]; `d = amax / 127`, round to nearest), for a GEMV.
pub fn quantize_q8_0_rows(x: &[f32], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if !k.is_multiple_of(32) || x.len() != n * k {
        return Err(AstralError::Invalid(format!("q8_0 rows: n {n} k {k}: {} values", x.len())));
    }
    let (mut qs, mut ds) = (Vec::with_capacity(n * k), Vec::with_capacity(n * k / 16));
    for blk in x.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let dh = f32_to_f16(d);
        let inv = if d > 0.0 { 1.0 / f16_to_f32(dh) } else { 0.0 };
        for &v in blk {
            qs.push(((v * inv).round().clamp(-127.0, 127.0) as i8) as u8);
        }
        ds.extend_from_slice(&dh.to_le_bytes());
    }
    Ok((qs, ds))
}

#[cfg(test)]
mod nvfp4_encode_tests {
    use super::*;

    #[test]
    fn q8_0_blocks_match_ggml() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 20.5) * 0.37).collect();
        let b = quantize_q8_0(&x).unwrap();
        assert_eq!(b.len(), 68);
        let mut y = vec![0f32; 64];
        for (blk, out) in b.as_chunks::<34>().0.iter().zip(y.as_chunks_mut::<32>().0) {
            dequant_q8_0(blk, out);
        }
        // Each value is within half a quantisation step (d / 2 = amax / 254) of the input.
        for (xb, yb) in x.as_chunks::<32>().0.iter().zip(y.as_chunks::<32>().0) {
            let half_step = xb.iter().fold(0f32, |m, v| m.max(v.abs())) / 254.0 * 1.001;
            for (a, c) in xb.iter().zip(yb) {
                assert!((a - c).abs() <= half_step, "{a} vs {c}");
            }
        }
        // The block's largest magnitude maps to +-127.
        assert_eq!(b[2] as i8, -127);
        assert!(quantize_q8_0(&x[..40]).is_err());
        assert_eq!(quantize_q8_0(&[0.0; 32]).unwrap(), vec![0u8; 34]);
    }

    #[test]
    fn q6_pack_round_trips_every_value() {
        // Two rows of 64 covering -32..=31 twice in different orders; unpacked as gemv.cu q6_unpack8 reads them.
        let (n, k) = (2usize, 64usize);
        let qs: Vec<u8> = (0..n * k).map(|i| (((i * 37 + i / k * 11) % 64) as i32 - 32) as i8 as u8).collect();
        let p = pack_q6_rows(&qs, n, k).unwrap();
        assert_eq!(p.len(), n * 3 * k / 4);
        for r in 0..n {
            let row = &p[r * 3 * k / 4..(r + 1) * 3 * k / 4];
            for c in 0..k {
                let (i, j) = (c / 8, c % 8);
                let lo = (row[4 * i + j / 2] >> (4 * (j % 2))) & 0xf;
                let h = u16::from_le_bytes([row[k / 2 + 2 * i], row[k / 2 + 2 * i + 1]]);
                let u = lo | ((((h >> (2 * j)) & 3) as u8) << 4);
                assert_eq!(((u ^ 32) as i32 - 32) as i8, qs[r * k + c] as i8, "row {r} column {c}");
            }
        }
        let mut bad = qs.clone();
        bad[70] = 32;
        assert!(pack_q6_rows(&bad, n, k).unwrap_err().to_string().contains("value 32 at row 1, column 6"));
        assert!(pack_q6_rows(&qs[..100], n, k).is_err());
    }

    #[test]
    fn q8_0_rejects_non_finite_input_and_scale() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = [0.0; 64];
            x[38] = bad;
            let err = quantize_q8_0(&x).unwrap_err().to_string();
            assert!(err.contains("non-finite input at block 1, lane 6"), "{err}");
        }
        let err = quantize_q8_0(&[f32::MAX; 32]).unwrap_err().to_string();
        assert!(err.contains("non-finite scale or inverse at block 0"), "{err}");
    }

    #[test]
    fn bf16_q8_0_planes_match_repack_across_threads_and_modes() {
        let (n, k) = (23usize, 96usize);
        let raw: Vec<u8> = (0..n * k)
            .flat_map(|i| {
                // Include zeros, negatives, varied magnitudes, and an all-zero block.
                let v = if i / 32 == 5 { 0.0f32 } else { ((i * 7919 % 2003) as f32 - 1001.0) * 1.37e-2 };
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let exact: Vec<f32> = raw.as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)).collect();

        // Standard Q8_0 (max = 127) matches quantize_q8_0 + repack_q8_0 bit-for-bit across thread counts.
        let want_blocks = quantize_q8_0(&exact).unwrap();
        let (want_qs, want_sc) = repack_q8_0(&want_blocks).unwrap();
        for threads in [1usize, 4, 7] {
            let (qs, sc) = quantize_bf16_q8_0_planes(&raw, k, 127, threads).unwrap();
            assert_eq!((qs, sc), (want_qs.clone(), want_sc.clone()), "max=127 threads={threads}");
        }

        // Clamped modes (max = 31, max = 15) are invariant across thread counts and stay within +-max.
        for max in [31u8, 15] {
            let (ref_qs, ref_sc) = quantize_bf16_q8_0_planes(&raw, k, max, 1).unwrap();
            assert!(ref_qs.iter().all(|&b| i32::from(b as i8).abs() <= i32::from(max)));
            for threads in [4usize, 7] {
                let (qs, sc) = quantize_bf16_q8_0_planes(&raw, k, max, threads).unwrap();
                assert_eq!((qs, sc), (ref_qs.clone(), ref_sc.clone()), "max={max} threads={threads}");
            }
        }

        // Empty input succeeds without spawning workers.
        let (empty_q, empty_s) = quantize_bf16_q8_0_planes(&[], 64, 127, 4).unwrap();
        assert!(empty_q.is_empty() && empty_s.is_empty());
    }

    #[test]
    fn bf16_q8_0_planes_reject_invalid_inputs() {
        let valid = vec![0u8; 2 * 64 * 2];
        // Invalid widths, misaligned byte lengths, and out-of-range max.
        assert!(quantize_bf16_q8_0_planes(&[], 0, 127, 4).is_err());
        assert!(quantize_bf16_q8_0_planes(&[0u8; 96], 48, 127, 4).is_err());
        assert!(quantize_bf16_q8_0_planes(&[0u8; 130], 64, 127, 4).is_err());
        assert!(quantize_bf16_q8_0_planes(&valid, 64, 0, 4).is_err());
        assert!(quantize_bf16_q8_0_planes(&valid, 64, 128, 4).is_err());

        // Mismatched destination slice lengths in _into.
        let (mut qs, mut sc) = (vec![0u8; 2 * 64], vec![0u8; 2 * 4]);
        assert!(quantize_bf16_q8_0_planes_into(&valid, 64, 127, 4, &mut qs[..64], &mut sc).is_err());
        assert!(quantize_bf16_q8_0_planes_into(&valid, 64, 127, 4, &mut qs, &mut sc[..4]).is_err());

        // Non-finite BF16 inputs (NaN, +Inf, -Inf) at block 3, lane 6 across multiple threads.
        for bad_bits in [0x7fc0u16, 0x7f80, 0xff80] {
            let mut b = vec![0u8; 4 * 64 * 2];
            let idx = (3 * 32 + 6) * 2;
            b[idx..idx + 2].copy_from_slice(&bad_bits.to_le_bytes());
            let err = quantize_bf16_q8_0_planes(&b, 64, 127, 4).unwrap_err().to_string();
            assert!(err.contains("non-finite input at block 3, lane 6"), "{err}");
        }

        // Non-finite scale (f16 overflow from large finite BF16) and non-finite inverse (subnormal BF16).
        for bad_bits in [0x7f7fu16, 0x0001] {
            let mut b = vec![0u8; 2 * 64 * 2];
            let idx = (2 * 32) * 2;
            b[idx..idx + 2].copy_from_slice(&bad_bits.to_le_bytes());
            let err = quantize_bf16_q8_0_planes(&b, 64, 127, 4).unwrap_err().to_string();
            assert!(err.contains("non-finite scale or inverse at block 2"), "{err}");
        }
    }

    #[test]
    fn quantization_rejects_overflow_before_sizing_planes() {
        let width = usize::MAX / 2 + 1;
        assert!(quantize_bf16_q8_0_planes(&[], width, 127, 1).is_err());
        assert!(quantize_bf16_q8_0_planes_into(&[], width, 127, 1, &mut [], &mut []).is_err());
        assert!(pack_q6_rows_parallel(&[], 2, width, 1).is_err());
        assert!(quantize_modelopt_nvfp4(&[], 2, width, 1.0).is_err());
        assert!(quantize_bf16_nvfp4(&[], 1, width, 1).is_err());
        assert!(quantize_bf16_nvfp4_rows(&[], 1, width, &[], 1).is_err());
        assert!(quantize_bf16_q8_0_planes_rows(&[], width, &[], 127, 1).is_err());
    }

    #[test]
    fn bf16_q8_0_planes_rows_match_gather_across_threads_and_validate() {
        let (total_rows, k) = (29usize, 96usize);
        let raw: Vec<u8> = (0..total_rows * k)
            .flat_map(|i| {
                let row = i / k;
                let v = if row == 5 { 0.0f32 } else { ((i * 7919 % 2003) as f32 - 1001.0) * 1.37e-2 };
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let rows: Vec<u32> = vec![0, 5, 7, 12, 19, 28, 3, 5];
        let gathered: Vec<u8> = rows.iter().flat_map(|&r| raw[r as usize * k * 2..(r as usize + 1) * k * 2].iter().copied()).collect();

        for max in [127u8, 31] {
            let (want_qs, want_sc) = quantize_bf16_q8_0_planes(&gathered, k, max, 1).unwrap();
            for threads in [1usize, 4, 7] {
                let (qs, sc) = quantize_bf16_q8_0_planes_rows(&raw, k, &rows, max, threads).unwrap();
                assert_eq!((qs, sc), (want_qs.clone(), want_sc.clone()), "max={max} threads={threads}");
            }
        }

        // Empty row selection succeeds without spawning workers.
        let (empty_q, empty_s) = quantize_bf16_q8_0_planes_rows(&raw, k, &[], 127, 4).unwrap();
        assert!(empty_q.is_empty() && empty_s.is_empty());

        // Out-of-bounds row index, invalid dimensions/max, and mismatched destination slices.
        assert!(quantize_bf16_q8_0_planes_rows(&raw, k, &[0, total_rows as u32], 127, 4).is_err());
        assert!(quantize_bf16_q8_0_planes_rows(&[], 64, &[0], 127, 4).is_err());
        assert!(quantize_bf16_q8_0_planes_rows(&raw, 48, &[0], 127, 4).is_err());
        assert!(quantize_bf16_q8_0_planes_rows(&raw, k, &[0], 0, 4).is_err());
        assert!(quantize_bf16_q8_0_planes_rows(&raw, k, &[0], 128, 4).is_err());
        let (mut qs, mut sc) = (vec![0u8; rows.len() * k], vec![0u8; rows.len() * (k / 16)]);
        assert!(quantize_bf16_q8_0_planes_rows_into(&raw, k, &rows, 127, 4, &mut qs[..k], &mut sc).is_err());
        assert!(quantize_bf16_q8_0_planes_rows_into(&raw, k, &rows, 127, 4, &mut qs, &mut sc[..k / 16]).is_err());

        // Non-finite BF16 values in selected rows are rejected with output block/lane index; unselected rows are ignored.
        let bpr = k / 32;
        for bad_bits in [0x7fc0u16, 0x7f80, 0xff80] {
            let mut bad = raw.clone();
            // Position 3 in `rows` is source row 12; block 1, lane 6 within that row -> output block 3 * bpr + 1.
            let idx = (12 * k + 32 + 6) * 2;
            bad[idx..idx + 2].copy_from_slice(&bad_bits.to_le_bytes());
            let err = quantize_bf16_q8_0_planes_rows(&bad, k, &rows, 127, 4).unwrap_err().to_string();
            assert!(err.contains(&format!("non-finite input at block {}, lane 6", 3 * bpr + 1)), "{err}");

            let mut unsel = raw.clone();
            let unsel_idx = (1 * k + 5) * 2;
            unsel[unsel_idx..unsel_idx + 2].copy_from_slice(&bad_bits.to_le_bytes());
            let (qs, sc) = quantize_bf16_q8_0_planes_rows(&unsel, k, &rows, 127, 4).unwrap();
            let (want_qs, want_sc) = quantize_bf16_q8_0_planes(&gathered, k, 127, 1).unwrap();
            assert_eq!((qs, sc), (want_qs, want_sc));
        }
    }

    #[test]
    fn pack_q6_rows_parallel_matches_serial_and_validates() {
        let (n, k) = (29usize, 96usize);
        let qs: Vec<u8> = (0..n * k).map(|i| (((i * 37 + i / k * 11) % 64) as i32 - 32) as i8 as u8).collect();
        let want = pack_q6_rows_parallel(&qs, n, k, 1).unwrap();
        for threads in [4usize, 7] {
            assert_eq!(pack_q6_rows_parallel(&qs, n, k, threads).unwrap(), want, "threads={threads}");
        }
        assert_eq!(pack_q6_rows(&qs, n, k).unwrap(), want);
        assert!(pack_q6_rows_parallel(&[], 0, 32, 4).unwrap().is_empty());

        let mut bad = qs.clone();
        bad[17 * k + 13] = 32;
        let err = pack_q6_rows_parallel(&bad, n, k, 7).unwrap_err().to_string();
        assert!(err.contains("value 32 at row 17, column 13"), "{err}");
    }

    #[test]
    fn nvfp4_round_trip_is_close() {
        // Pseudo-random values over a few orders of magnitude, and an all-zero sub-block.
        let mut x: Vec<f32> = (0..640).map(|i| ((i as f32 * 0.7311).sin() * 3.0) * 10f32.powi((i / 64) % 4 - 2)).collect();
        for v in &mut x[64..80] {
            *v = 0.0;
        }
        let blocks = quantize_nvfp4(&x).unwrap();
        assert_eq!(blocks.len(), x.len() / 64 * 36);
        let mut y = vec![0f32; x.len()];
        for (b, out) in blocks.as_chunks::<36>().0.iter().zip(y.as_chunks_mut::<64>().0) {
            dequant_nvfp4(b, out);
        }
        for sb in 0..x.len() / 16 {
            let (xs, ys) = (&x[sb * 16..sb * 16 + 16], &y[sb * 16..sb * 16 + 16]);
            let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (a, b) in xs.iter().zip(ys) {
                // e2m1 steps are at most 1/6 of the sub-block's range (plus scale rounding).
                assert!((a - b).abs() <= amax * 0.2 + 1e-30, "sub-block {sb}: {a} vs {b} (amax {amax})");
            }
        }
        assert!(y[64..80].iter().all(|&v| v == 0.0));
    }
}
