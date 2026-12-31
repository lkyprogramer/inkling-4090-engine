// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! CPU reference decoders of the IQ formats an ISTA GSQ-RCO GGUF uses for its routed experts (Q4-17Q H1): IQ1_M,
//! IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, and IQ4_XS and Q4_K of Unsloth's UD-IQ3_S; 256 elements a block. Written from llama.cpp/ggml's
//! `dequantize_row_*` (ggml-quants.c, MIT License, Copyright (c) 2023-2026 The ggml authors) with the same f32
//! operations in the same order, so the outputs are bit-identical to them; the fixtures in `fixtures/` are real blocks
//! of the GGUF decoded by llama.cpp's own functions (tools/q4/iq_fixture.py). Every GPU kernel for these formats is
//! tested against these functions.
#![allow(clippy::needless_range_loop)] // the loops mirror ggml's, index for index

use crate::f16_to_f32;
use crate::iq_tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};

/// Elements per IQ block.
pub const QK_K: usize = 256;
/// IQ1_M / IQ1_S: the shift every grid value takes (`IQ1S_DELTA`, `IQ1M_DELTA`).
const IQ1_DELTA: f32 = 0.125;

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Byte `j` of a grid entry (the tables are little-endian bytes packed in an integer, read through a `uint8_t *`).
fn gb(g: u64, j: usize) -> f32 {
    f32::from((g >> (8 * j)) as u8)
}

fn signed(v: f32, signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -v
    } else {
        v
    }
}

/// `dequantize_row_iq2_xxs`, one 66-byte block: d (f16), 32 u16 of grid indices, signs and scales.
pub fn dequant_iq2_xxs(b: &[u8; 66], y: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16_at(b, 0));
    for ib32 in 0..QK_K / 32 {
        let o = 2 + 8 * ib32;
        let a1 = u32_at(b, o + 4);
        let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let g = IQ2XXS_GRID[b[o + l] as usize];
            let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = signed(db * gb(g, j), signs, j);
            }
        }
    }
}

/// `dequantize_row_iq2_xs`, one 74-byte block: d, 32 u16 (9-bit grid index, 7-bit sign index), 8 scale bytes.
pub fn dequant_iq2_xs(b: &[u8; 74], y: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16_at(b, 0));
    for ib32 in 0..QK_K / 32 {
        let s = b[66 + ib32];
        let db = [d * (0.5 + (s & 0xf) as f32) * 0.25, d * (0.5 + (s >> 4) as f32) * 0.25];
        for l in 0..4 {
            let q = u16_at(b, 2 + 2 * (4 * ib32 + l));
            let g = IQ2XS_GRID[(q & 511) as usize];
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = signed(db[l / 2] * gb(g, j), signs, j);
            }
        }
    }
}

/// `dequantize_row_iq2_s`, one 82-byte block: d, 32 index bytes, 32 sign bytes, 8 high-index bytes, 8 scale bytes.
pub fn dequant_iq2_s(b: &[u8; 82], y: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16_at(b, 0));
    for ib32 in 0..QK_K / 32 {
        let s = b[74 + ib32];
        let db = [d * (0.5 + (s & 0xf) as f32) * 0.25, d * (0.5 + (s >> 4) as f32) * 0.25];
        let qh = u32::from(b[66 + ib32]);
        for l in 0..4 {
            let idx = u32::from(b[2 + 4 * ib32 + l]) | ((qh << (8 - 2 * l)) & 0x300);
            let g = IQ2S_GRID[idx as usize];
            let signs = b[2 + 32 + 4 * ib32 + l];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = signed(db[l / 2] * gb(g, j), signs, j);
            }
        }
    }
}

/// `dequantize_row_iq3_xxs`, one 98-byte block: d, 64 grid index bytes, 8 u32 of signs and scales.
pub fn dequant_iq3_xxs(b: &[u8; 98], y: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16_at(b, 0));
    for ib32 in 0..QK_K / 32 {
        let a = u32_at(b, 2 + 64 + 4 * ib32);
        let db = d * (0.5 + (a >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
            let g1 = u64::from(IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l] as usize]);
            let g2 = u64::from(IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l + 1] as usize]);
            let o = 32 * ib32 + 8 * l;
            for j in 0..4 {
                y[o + j] = signed(db * gb(g1, j), signs, j);
                y[o + j + 4] = signed(db * gb(g2, j), signs, j + 4);
            }
        }
    }
}

/// `dequantize_row_iq3_s`, one 110-byte block: d, 64 index bytes, 8 high-index bytes, 32 sign bytes, 4 scale bytes
/// (a nibble for each 32 elements).
pub fn dequant_iq3_s(b: &[u8; 110], y: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16_at(b, 0));
    for ib32 in 0..QK_K / 32 {
        let s = b[106 + ib32 / 2];
        let db = d * (1 + 2 * u32::from(if ib32 % 2 == 0 { s & 0xf } else { s >> 4 })) as f32;
        let qh = u32::from(b[66 + ib32]);
        for l in 0..4 {
            let i1 = u32::from(b[2 + 8 * ib32 + 2 * l]) | ((qh << (8 - 2 * l)) & 256);
            let i2 = u32::from(b[2 + 8 * ib32 + 2 * l + 1]) | ((qh << (7 - 2 * l)) & 256);
            let (g1, g2) = (u64::from(IQ3S_GRID[i1 as usize]), u64::from(IQ3S_GRID[i2 as usize]));
            let signs = b[74 + 4 * ib32 + l];
            let o = 32 * ib32 + 8 * l;
            for j in 0..4 {
                y[o + j] = signed(db * gb(g1, j), signs, j);
                y[o + j + 4] = signed(db * gb(g2, j), signs, j + 4);
            }
        }
    }
}

/// `dequantize_row_iq1_m`, one 56-byte block: 32 index bytes, 16 bytes of high index bits and shift signs, 8 bytes
/// of 3-bit scales whose top nibbles hold the block's f16 scale.
pub fn dequant_iq1_m(b: &[u8; 56], y: &mut [f32; QK_K]) {
    let sc = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
    let d = f16_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    for ib in 0..QK_K / 32 {
        let s = u32::from(sc[ib / 2]);
        let dl = [d * (2 * ((s >> (6 * (ib % 2))) & 0x7) + 1) as f32, d * (2 * ((s >> (6 * (ib % 2) + 3)) & 0x7) + 1) as f32];
        let (qs, qh) = (&b[4 * ib..4 * ib + 4], [u32::from(b[32 + 2 * ib]), u32::from(b[32 + 2 * ib + 1])]);
        let idx = [u32::from(qs[0]) | ((qh[0] << 8) & 0x700), u32::from(qs[1]) | ((qh[0] << 4) & 0x700), u32::from(qs[2]) | ((qh[1] << 8) & 0x700), u32::from(qs[3]) | ((qh[1] << 4) & 0x700)];
        let delta = [qh[0] & 0x08, qh[0] & 0x80, qh[1] & 0x08, qh[1] & 0x80].map(|m| if m != 0 { -IQ1_DELTA } else { IQ1_DELTA });
        for l in 0..4 {
            let g = IQ1S_GRID[idx[l] as usize];
            for j in 0..8 {
                y[32 * ib + 8 * l + j] = dl[l / 2] * (f32::from((g >> (8 * j)) as u8 as i8) + delta[l]);
            }
        }
    }
}

/// ggml's `kvalues_iq4nl`: the values of IQ4_XS (and IQ4_NL) by nibble.
const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// `dequantize_row_iq4_xs`, one 136-byte block: d, a u16 of high scale bits (2 for each 32 elements), 4 bytes of low scale
/// nibbles, 128 value bytes (of 32 elements the first 16 in the low nibbles, the others in the high ones).
pub fn dequant_iq4_xs(b: &[u8; 136], y: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16_at(b, 0));
    let sh = u32::from(u16_at(b, 2));
    for ib in 0..QK_K / 32 {
        let ls = (u32::from(b[4 + ib / 2]) >> (4 * (ib % 2))) & 0xf | ((sh >> (2 * ib)) & 3) << 4;
        let dl = d * (ls as i32 - 32) as f32;
        for j in 0..16 {
            let q = b[8 + 16 * ib + j];
            y[32 * ib + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q & 0xf)]);
            y[32 * ib + 16 + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
        }
    }
}

/// `dequantize_row_q4_K`, one 144-byte block: d, dmin (f16), 12 bytes of 6-bit scales and offsets of the 8 groups of 32, 128 value bytes
/// (of 64 elements the first 32 in the low nibbles, the others in the high ones). A weight is d s q - dmin m.
pub fn dequant_q4_k(b: &[u8; 144], y: &mut [f32; QK_K]) {
    let (d, dmin) = (f16_to_f32(u16_at(b, 0)), f16_to_f32(u16_at(b, 2)));
    let s = &b[4..16];
    for g in 0..QK_K / 32 {
        let (sc, m) = if g < 4 { (s[g] & 63, s[g + 4] & 63) } else { ((s[g + 4] & 0xf) | (s[g - 4] >> 6) << 4, (s[g + 4] >> 4) | (s[g] >> 6) << 4) };
        let (d1, m1) = (d * f32::from(sc), dmin * f32::from(m));
        for j in 0..32 {
            y[32 * g + j] = d1 * f32::from((b[16 + 32 * (g / 2) + j] >> (4 * (g % 2))) & 0xf) - m1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dequantize, GgmlType};

    fn fixture(name: &str) -> (Vec<u8>, Vec<u32>) {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures");
        let b = std::fs::read(format!("{dir}/iq_{name}.bin")).unwrap();
        let y = std::fs::read(format!("{dir}/iq_{name}.f32")).unwrap();
        (b, y.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    #[test]
    fn sign_tables_are_the_parity_rule() {
        for (i, &s) in KSIGNS_IQ2XS.iter().enumerate() {
            assert_eq!(u32::from(s), i as u32 | ((i as u32).count_ones() & 1) << 7, "ksigns {i}");
        }
        for (j, &m) in KMASK_IQ2XS.iter().enumerate() {
            assert_eq!(m, 1 << j);
        }
    }

    /// A group with scale 0 keeps its offset, in the first four groups and in the last four (whose high bits sit elsewhere).
    #[test]
    fn q4_k_offset_without_scale() {
        let mut b = [0x55u8; 144];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d 1
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin 0.5
        b[4..16].fill(0);
        b[4 + 5] = 7 | 2 << 6; // offset of group 1, and the high bits of group 5's
        b[4 + 9] = 3 << 4; // group 5: scale 0, offset 2 << 4 | 3
        let mut y = [1f32; QK_K];
        dequant_q4_k(&b, &mut y);
        for (g, want) in [0.0, -3.5, 0.0, 0.0, 0.0, -17.5, 0.0, 0.0].into_iter().enumerate() {
            assert!(y[32 * g..32 * (g + 1)].iter().all(|&v| v == want), "group {g}: {} vs {want}", y[32 * g]);
        }
    }

    /// Real blocks of the ISTA IQ3_S GGUF (IQ4_XS, Q4_K: of Unsloth's UD-IQ3_S) against llama.cpp's `dequantize_row_*` (532d674), bit for bit.
    #[test]
    fn real_blocks_match_llama_cpp_bit_for_bit() {
        for (name, ty) in [
            ("iq1_m", GgmlType::Iq1M),
            ("iq2_xxs", GgmlType::Iq2Xxs),
            ("iq2_xs", GgmlType::Iq2Xs),
            ("iq2_s", GgmlType::Iq2S),
            ("iq3_xxs", GgmlType::Iq3Xxs),
            ("iq3_s", GgmlType::Iq3S),
            ("iq4_xs", GgmlType::Iq4Xs),
            ("q4_k", GgmlType::Q4K),
        ] {
            let (b, want) = fixture(name);
            let got = dequantize(ty, &b, want.len()).unwrap();
            assert_eq!(got.len(), 8 * QK_K, "{name}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), *w, "{name} element {i}: {g} vs {}", f32::from_bits(*w));
            }
            assert!(got.iter().any(|v| *v != 0.0), "{name}: all zero");
            assert!(dequantize(ty, &b[1..], want.len() - 1).is_err(), "{name}: size check");
        }
    }
}
